import unittest

from textstats.stats import average_sentence_length, reading_time, top_words, word_count


class StatsTest(unittest.TestCase):
    def test_word_count(self):
        self.assertEqual(word_count("Don't stop me now."), 4)

    def test_top_words_ties_alphabetical(self):
        text = "b a c b a d"
        self.assertEqual(top_words(text, 3), [("a", 2), ("b", 2), ("c", 1)])

    def test_average_sentence_length(self):
        self.assertEqual(average_sentence_length("One two three. Four five!"), 2.5)
        self.assertEqual(average_sentence_length(""), 0.0)

    def test_reading_time(self):
        self.assertEqual(reading_time("word " * 199), 1)
        self.assertEqual(reading_time("word " * 201), 2)
        self.assertEqual(reading_time(""), 0)


if __name__ == "__main__":
    unittest.main()
