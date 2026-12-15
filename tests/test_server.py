import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from airgap.server import create_app  # noqa: E402

CHUNKS = [{"cite": "FM 5-0, para 5-12", "section": "MDMP", "text": "The MDMP has seven steps."},
          {"cite": "FM 6-99, p. A-174", "section": "SPOTREP", "text": "Report number S055."}]


class FakeAssistant:
    def ask(self, q):
        refused = "javelin" in q.lower()
        return dict(question=q, answer="NOT IN DOCUMENTS" if refused else "Seven steps [1].", refused=refused,
                    gate=refused, citations=[] if refused else ["FM 5-0, para 5-12"], passage_ids=[0, 1],
                    retrieval_s=0.1, llm_s=0.2)


class FakeAgent:
    def ask(self, q):
        return dict(question=q, answer="11 casualties [Q1].", refused=False, manual_citations=[],
                    steps=[{"tool": "run_sql", "query": "SELECT 11"}],
                    queries=[{"sql": "SELECT 11", "columns": ["n"], "rows": [[11]]}], seconds=1.0)


@pytest.fixture
def client():
    return TestClient(create_app(FakeAssistant(), FakeAgent(), CHUNKS, info={"model": "fake"}))


def test_health_and_page(client):
    assert client.get("/health").json()["status"] == "ok"
    page = client.get("/")
    assert page.status_code == 200 and "Airgap RAG" in page.text and "http://" not in page.text.replace(
        "http://www.w3.org", "")   # no external assets: the page must work offline


def test_rag_answer_with_passages(client):
    d = client.post("/ask", json={"question": "How many steps does the MDMP have?"}).json()
    assert d["answer"] == "Seven steps [1]." and d["sources"] == ["FM 5-0, para 5-12"]
    assert [p["cite"] for p in d["passages"]] == ["FM 5-0, para 5-12", "FM 6-99, p. A-174"]
    assert d["refused_by"] is None


def test_refusal_reason(client):
    d = client.post("/ask", json={"question": "What is the Javelin range?"}).json()
    assert d["refused"] and d["refused_by"] == "retrieval score"


def test_agent_mode(client):
    d = client.post("/ask", json={"question": "How many casualties?", "mode": "agent"}).json()
    assert d["mode"] == "agent" and d["queries"][0]["rows"] == [[11]]


@pytest.mark.parametrize("body", [{"question": "hi"}, {"question": "valid question", "mode": "shell"}, {}])
def test_bad_requests(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_agent_unavailable():
    c = TestClient(create_app(FakeAssistant(), None, CHUNKS))
    assert c.post("/ask", json={"question": "How many casualties?", "mode": "agent"}).status_code == 400
