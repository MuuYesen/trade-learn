"""Official MonitorConnection/SegmentSender stop paths: short drain client, no same-stop replay, no second receipt GET."""
import threading
import time

from tests.test_monitor_bootstrap import options
from tests.test_segment_sender import settings, source
from tests.windows_private_directory import make_private_test_directory


def _bound_sender(tmp_path, monkeypatch, boto_client):
    import leafquant_monitor.bootstrap as bootstrap
    from leafquant_monitor.logger import MonitorSettings

    make_private_test_directory(tmp_path)
    monkeypatch.setattr(bootstrap, "require_sqs_dependencies", lambda: (boto_client, lambda **kw: kw))
    remote = bootstrap.MonitorConnection(**options())
    bound, factory = remote.bind(MonitorSettings(
        "TESTSRC", "strategy", "account", str(tmp_path),
        receipt_origin="https://receipts.example.org", archive_binding_id="internal-test"))
    sender = factory(bound, flush=lambda: None)
    return remote, sender


def test_official_monitor_connection_builds_a_short_drain_client(monkeypatch, tmp_path):
    created = []

    class Client:
        def close(self):
            pass

        def send_message(self, **kwargs):
            return {"MessageId": "ack"}

    class Boto:
        def client(self, name, **kwargs):
            created.append(kwargs["config"])
            return Client()

    remote, sender = _bound_sender(tmp_path, monkeypatch, Boto())
    source(tmp_path)
    sender.drain_seconds = 1
    sender.stop.set()
    sender.start()
    sender.close(timeout=5)
    remote.close()
    assert created, "start-then-stop never built an SQS client"
    drain = created[-1]
    assert drain["connect_timeout"] == 3
    assert drain["read_timeout"] == 3
    assert drain["retries"]["total_max_attempts"] == 1


def test_normal_stop_after_regular_send_switches_to_the_short_drain_client(monkeypatch, tmp_path):
    created = []
    posted = threading.Event()

    class Client:
        def close(self):
            pass

        def send_message(self, **kwargs):
            posted.set()
            return {"MessageId": "ack"}

    class Boto:
        def client(self, name, **kwargs):
            created.append(kwargs["config"])
            return Client()

    remote, sender = _bound_sender(tmp_path, monkeypatch, Boto())
    source(tmp_path)
    sender.interval = 60
    sender.start()
    assert posted.wait(2)
    assert created[0]["connect_timeout"] == 5
    assert created[0]["read_timeout"] == 10
    sender.stop.set()
    sender.close(timeout=5)
    remote.close()
    drain = created[-1]
    assert drain["connect_timeout"] == 3
    assert drain["read_timeout"] == 3
    assert drain["retries"]["total_max_attempts"] == 1


def test_uncertain_ack_after_stop_is_not_reposted_during_drain(monkeypatch, tmp_path):
    entered, release = threading.Event(), threading.Event()
    posts = []

    class Client:
        def close(self):
            pass

        def send_message(self, **kwargs):
            posts.append(kwargs["MessageDeduplicationId"])
            if len(posts) == 1:
                entered.set()
                assert release.wait(2)
                raise TimeoutError("ACK lost after the queue accepted the POST")
            return {"MessageId": "ack"}

    class Boto:
        def client(self, name, **kwargs):
            return Client()

    remote, sender = _bound_sender(tmp_path, monkeypatch, Boto())
    source(tmp_path)
    sender.interval = 60
    sender.start()
    assert entered.wait(2)
    sender.stop.set()
    release.set()
    sender.close(timeout=5)
    remote.close()
    assert posts, "regular pass never posted"
    assert posts.count(posts[0]) == 1, posts

    resumed = []

    class ResumeClient:
        def close(self):
            pass

        def send_message(self, **kwargs):
            resumed.append(kwargs["MessageDeduplicationId"])
            return {"MessageId": "ack"}

    class ResumeBoto:
        def client(self, name, **kwargs):
            return ResumeClient()

    remote, sender = _bound_sender(tmp_path, monkeypatch, ResumeBoto())
    sender.interval = 60
    sender.start()
    deadline = time.monotonic() + 2
    while posts[0] not in resumed and time.monotonic() < deadline:
        time.sleep(0.05)
    sender.stop.set()
    sender.close(timeout=5)
    remote.close()
    assert posts[0] in resumed, resumed


def test_stop_during_first_receipt_get_does_not_start_the_second(monkeypatch, tmp_path):
    from leafquant_monitor.sender import SegmentSender

    make_private_test_directory(tmp_path)
    first = source(tmp_path)
    second = first.with_name("b" * 32 + "-00000000000000000001.log")
    second.write_bytes(first.read_bytes())
    second.with_suffix(".native-time.json").write_text(first.with_suffix(".native-time.json").read_text())
    second.with_suffix(".native-time.json").chmod(0o600)

    class Queue:
        def send_message(self, **kwargs):
            return {"MessageId": "ack"}

    fetches = []
    entered, release = threading.Event(), threading.Event()
    stop = threading.Event()
    block = {"on": False}

    class Receipts:
        def fetch(self, **kwargs):
            if not block["on"]:
                return None
            fetches.append(kwargs["seal_event_id"])
            if len(fetches) == 1:
                entered.set()
                assert release.wait(2)
            return None

    sender = SegmentSender(settings(tmp_path), Queue(), "queue", receipt_client=Receipts())
    sender.send_once()
    assert sender.outbox.db.execute(
        "SELECT count(*) FROM source_files WHERE manifest IS NOT NULL").fetchone()[0] == 2
    block["on"] = True
    sender.outbox.db.execute("DELETE FROM receipt_retries")

    def stop_during_fetch():
        assert entered.wait(2)
        stop.set()
        release.set()

    threading.Thread(target=stop_during_fetch).start()
    sender.send_once(stop=stop)
    sender.close()
    assert fetches, "receipt poll never started"
    assert len(fetches) == 1, fetches


def test_stop_already_set_does_not_start_any_receipt_get(tmp_path):
    from leafquant_monitor.sender import SegmentSender

    make_private_test_directory(tmp_path)
    first = source(tmp_path)
    second = first.with_name("b" * 32 + "-00000000000000000001.log")
    second.write_bytes(first.read_bytes())
    second.with_suffix(".native-time.json").write_text(first.with_suffix(".native-time.json").read_text())
    second.with_suffix(".native-time.json").chmod(0o600)

    class Queue:
        def send_message(self, **kwargs):
            return {"MessageId": "ack"}

    fetches = []

    class Receipts:
        def fetch(self, **kwargs):
            fetches.append(kwargs["seal_event_id"])
            return None

    sender = SegmentSender(settings(tmp_path), Queue(), "queue", receipt_client=Receipts())
    sender.send_once()
    sender.outbox.db.execute("DELETE FROM receipt_retries")
    fetches.clear()
    stop = threading.Event()
    stop.set()
    sender.send_once(stop=stop)
    sender.close()
    assert fetches == []
