"""Paper store and chunking: citable byte ranges, generation identity and tamper detection."""

from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from search_retrieval.paperstore.chunking import check_chunks, chunk_text, digest
from search_retrieval.paperstore.lexical import normalized_title
from search_retrieval.paperstore.store import PaperRecord, PaperStore, StoreError, build

from agent_fixtures import CLAIMS, PAPERS, make_store


class Chunking(unittest.TestCase):
    def test_properties_hold_on_random_multibyte_text(self):
        rng = random.Random(7)
        alphabet = ["a", "b", " ", " ", "\n", "\n\n", "é", "→", "数", "😀", ".", "word"]
        for _ in range(300):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 400)))
            for limit in (16, 40, 128):
                ranges = chunk_text(text, limit)
                check_chunks(text, ranges, limit)
                self.assertEqual(ranges, chunk_text(text, limit))

    def test_calculated_example(self):
        text = "alpha beta\n\ngamma delta epsilon"
        self.assertEqual(chunk_text(text, 16), [(0, 10), (12, 23), (24, 31)])
        data = text.encode()
        self.assertEqual([data[a:b] for a, b in chunk_text(text, 16)], [b"alpha beta", b"gamma delta", b"epsilon"])

    def test_check_rejects_lost_content_and_split_code_points(self):
        with self.assertRaises(ValueError):
            check_chunks("abc def", [(0, 3)], 16)
        with self.assertRaises(UnicodeDecodeError):
            check_chunks("é", [(0, 1), (1, 2)], 16)


class Store(unittest.TestCase):
    def test_passages_resolve_to_bytes_of_their_source(self):
        with TemporaryDirectory() as temp:
            store = make_store(temp)
            full = PAPERS[0].full_text.encode("utf-8")
            body = [p for p in store.passages("p1") if p.source == "full_paper"]
            self.assertGreater(len(body), 1)
            for passage in body:
                self.assertEqual(full[passage.byte_start:passage.byte_end].decode(), passage.text)
                self.assertEqual(digest(passage.text.encode()), passage.sha256)
            head = store.passage("p1:0")
            self.assertEqual(head.text, f"{PAPERS[0].title} {PAPERS[0].abstract}")
            self.assertFalse(store.paper("p2").has_full_text)
            self.assertEqual(store.paper("p2").n_chunks, 1)

    def test_generation_ignores_insertion_order_and_changes_with_content(self):
        with TemporaryDirectory() as temp:
            a = build(PAPERS, Path(temp) / "a.sqlite", name="x", max_bytes=64)
            b = build(list(reversed(PAPERS)), Path(temp) / "b.sqlite", name="x", max_bytes=64)
            changed = [PaperRecord(p.paper_id, p.title, p.abstract + ("!" if p.paper_id == "p3" else ""), p.full_text)
                       for p in PAPERS]
            c = build(changed, Path(temp) / "c.sqlite", name="x", max_bytes=64)
            self.assertEqual(a, b)
            self.assertNotEqual(a, c)
            PaperStore(Path(temp) / "a.sqlite").verify()

    def test_sentence_corpus_maps_ordinal_to_sentence_index(self):
        with TemporaryDirectory() as temp:
            store = make_store(temp, CLAIMS, "claims")
            self.assertEqual(store.paper("c2").sentences, ["Vitamin D did not reduce fractures.", "Adherence was high."])
            self.assertEqual(store.passage("c2:2").text, "Adherence was high.")
            with self.assertRaises(StoreError):
                build([PaperRecord("x", "t", "a b", sentences=("a", "c"))], Path(temp) / "bad.sqlite", name="x")

    def test_tampering_is_detected(self):
        with TemporaryDirectory() as temp:
            store = make_store(temp)
            connection = sqlite3.connect(store.path)
            connection.execute("UPDATE papers SET full_text = replace(full_text, 'BM25', 'BM26') WHERE paper_id = 'p1'")
            connection.commit()
            connection.close()
            with self.assertRaises(StoreError):
                PaperStore(store.path).verify()

    def test_duplicates_and_reserved_characters_are_rejected(self):
        with TemporaryDirectory() as temp:
            with self.assertRaises(StoreError):
                build([PAPERS[0], PAPERS[0]], Path(temp) / "d.sqlite", name="x")
            with self.assertRaises(StoreError):
                build([PaperRecord("a:b", "t", "a")], Path(temp) / "e.sqlite", name="x")
            with self.assertRaises(FileExistsError):
                make_store(temp), make_store(temp)

    def test_title_lookup_is_exact_after_normalization(self):
        with TemporaryDirectory() as temp:
            store = make_store(temp)
            self.assertEqual(store.by_title("BM25 Strikes Back!"), ["p2"])
            self.assertEqual(store.by_title("BM25 strikes"), [])
            self.assertEqual(normalized_title("Café — RAG"), "cafe rag")


if __name__ == "__main__":
    unittest.main()
