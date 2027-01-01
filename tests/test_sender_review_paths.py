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


def _sources(tmp_path, count):
    first = source(tmp_path)
    paths = [first]
    for index in range(1, count):
        path = first.with_name(chr(ord("a") + index) * 32 + f"-{index:020d}.log")
        path.write_bytes(first.read_bytes())
        path.with_suffix(".native-time.json").write_text(first.with_suffix(".native-time.json").read_text())
        path.with_suffix(".native-time.json").chmod(0o600)
        paths.append(path)
    return paths


def test_stop_deadline_is_not_reopened_after_the_inflight_regular_ack(monkeypatch, tmp_path):
    clock = {"now": 0.0}
    entered, release = threading.Event(), threading.Event()
    drain_posts = []

    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])

    class Regular:
        def close(self):
            pass

        def send_message(self, **kwargs):
            entered.set()
            assert release.wait(2)
            clock["now"] = 14.0
            return {"MessageId": "ack"}

    class Drain:
        def close(self):
            pass

        def send_message(self, **kwargs):
            drain_posts.append(clock["now"])
            clock["now"] += 5.9
            return {"MessageId": "ack"}

    class Boto:
        def client(self, name, **kwargs):
            timeout = kwargs["config"]["connect_timeout"]
            return Drain() if timeout == 3 else Regular()

    remote, sender = _bound_sender(tmp_path, monkeypatch, Boto())
    _sources(tmp_path, 4)
    sender.interval = 60
    sender.drain_seconds = 15
    sender.start()
    assert entered.wait(2)
    clock["now"] = 0.0
    sender.stop.set()
    release.set()
    sender.close(timeout=5)
    remote.close()
    assert drain_posts, "drain never posted after the regular ACK"
    assert clock["now"] <= 30.0, (clock["now"], drain_posts, sender._stop_deadline)
    assert sender._stop_deadline == 15.0


def test_stop_during_receipt_request_does_not_start_the_get(monkeypatch, tmp_path):
    from leafquant_monitor.sender import SegmentSender

    make_private_test_directory(tmp_path)
    _sources(tmp_path, 2)

    class Queue:
        def send_message(self, **kwargs):
            return {"MessageId": "ack"}

    fetches = []
    stop = threading.Event()
    block = {"on": False}

    class Receipts:
        def fetch(self, **kwargs):
            if block["on"]:
                fetches.append(kwargs["seal_event_id"])
            return None

    sender = SegmentSender(settings(tmp_path), Queue(), "queue", receipt_client=Receipts())
    sender.send_once()
    sender.outbox.db.execute("DELETE FROM receipt_retries")
    original = sender.outbox.receipt_request

    def receipt_request(file_id):
        request = original(file_id)
        if block["on"]:
            stop.set()
        return request

    sender.outbox.receipt_request = receipt_request
    block["on"] = True
    sender.send_once(stop=stop)
    sender.close()
    assert fetches == []


def test_stop_during_pending_prepare_does_not_start_the_post(monkeypatch, tmp_path):
    from leafquant_monitor.sender import SegmentSender
    from leafquant_monitor.sqs_transport import SourceEnvelope

    make_private_test_directory(tmp_path)
    source(tmp_path)
    posts = []
    stop = threading.Event()

    class Queue:
        def send_message(self, **kwargs):
            posts.append(kwargs["MessageDeduplicationId"])
            return {"MessageId": "ack"}

    original = SourceEnvelope.from_json

    def from_json(body):
        stop.set()
        return original(body)

    monkeypatch.setattr(SourceEnvelope, "from_json", staticmethod(from_json))
    sender = SegmentSender(settings(tmp_path), Queue(), "queue", receipt_client=type("R", (), {"fetch": lambda *a, **k: None})())
    sender.send_once(stop=stop)
    sender.close()
    assert posts == []


def test_stop_during_uncertain_insert_does_not_leave_a_fake_marker(tmp_path):
    from leafquant_monitor.sender import SegmentSender

    make_private_test_directory(tmp_path)
    source(tmp_path)
    posts = []
    stop = threading.Event()

    class Queue:
        def send_message(self, **kwargs):
            posts.append(kwargs["MessageDeduplicationId"])
            return {"MessageId": "ack"}

    sender = SegmentSender(settings(tmp_path), Queue(), "queue",
                           receipt_client=type("R", (), {"fetch": lambda *a, **k: None})())

    def trace(sql):
        if "INSERT" in sql.upper() and "source_uncertain" in sql:
            stop.set()

    sender.outbox.db.set_trace_callback(trace)
    try:
        sender.send_once(stop=stop)
    except TimeoutError:
        pass
    assert posts == []
    pending = sender.outbox.db.execute("SELECT count(*) FROM source_pending").fetchone()[0]
    uncertain = sender.outbox.db.execute("SELECT count(*) FROM source_uncertain").fetchone()[0]
    assert pending >= 1
    assert uncertain == 0, (pending, uncertain)
    sender.outbox.db.set_trace_callback(None)
    sender.drain(deadline=time.monotonic() + 15)
    sender.close()
    assert posts, (pending, uncertain, posts)
