import pytest

from evaluation.medlineplus import Summary, duplicate, shingles


def parse(body):
    reader = Summary()
    reader.feed(body)
    return reader.finish()


def test_headings_and_qualified_list_are_kept_together():
    sections = parse('<h3>When to seek help</h3><p class="">Do not ignore:</p>'
                     '<ul><li>Sudden weakness</li><li>Breathing problems</li></ul>'
                     '<p>Other information follows.</p>')
    assert sections == [{"heading": "When to seek help",
                         "paragraphs": ["Do not ignore: • Sudden weakness • Breathing problems",
                                        "Other information follows."]}]


@pytest.mark.parametrize("body", ['<img src="asset.jpg"><p>Text</p>',
                                  '<p class="NLMattribution">Text</p>',
                                  '<table><tr><td>Text</td></tr></table>'])
def test_excludes_markup_requiring_review(body):
    with pytest.raises(ValueError, match="complex_markup_or_attribution_review"):
        parse(body)


def test_deduplication_uses_meaningful_content_windows():
    text = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen"
    sources = [("source", text, shingles(text))]
    assert duplicate(text.upper(), sources) == ("source", "exact_duplicate")
    assert duplicate(text + " seventeen", sources) == ("source", "near_duplicate")
    assert duplicate("different words", sources) == (None, None)
