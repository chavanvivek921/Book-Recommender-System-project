import unittest
from app import app, books, data, seeds


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_export(self):
        for k in seeds:
            for mode in ["hybrid", "similar"]:
                if mode == "similar" and mode not in books[k]:
                    continue
                picks = books[k][mode]
                self.assertEqual(len(set(picks)), 4)
                self.assertNotIn(k, picks)
                for item in picks:
                    self.assertIn(item, books)
        self.assertEqual(sum("similar" in books[k] for k in seeds), 706)
        self.assertEqual(set(data["rated"] + data["activity"]) - seeds, set())

    def test_home(self):
        for url in ["/", "/?sort=rated"]:
            self.assertEqual(self.client.get(url).data.count(b"<article "), 50)
        for path, mode in [("/", "activity"), ("/?sort=rated", "rated")]:
            html = self.client.get(path).get_data(as_text=True)
            self.assertIn("Top 50 Books", html)
            self.assertEqual(html.split('data-key="')[1][:10], data[mode][0])
        self.assertEqual(self.client.get("/health").json["searchable"], len(seeds))

    def test_search(self):
        for q in [
            "1984",
            "Animal Farm",
            "The Da Vinci Code",
            "The Hobbit",
            "Message in a Bottle",
            "Harry Potter and the Chamber of Secrets",
        ]:
            r = self.client.post(
                "/recommend_books", data={"user_input": q}, follow_redirects=True
            )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.data.count(b"<article "), 4, q)
        self.assertIn(
            b"Animal Farm",
            self.client.get("/recommend?id=0451524934&mode=similar").data,
        )
        self.assertTrue(self.client.get("/search?q=Orwell").json)
        self.assertIn(
            b"No matching", self.client.get("/recommend?q=nonexistentxyz").data
        )
        self.assertEqual(self.client.get("/recommend?id=missing").status_code, 404)

    def test_shelf(self):
        self.assertEqual(
            self.client.get("/saved?ids=0451524934,0451524934,missing").data.count(
                b"<article "
            ),
            1,
        )
