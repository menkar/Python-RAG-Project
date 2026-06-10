import arxiv
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

client = arxiv.Client()

search = arxiv.Search(
    query="Large language models",
    max_results=2,
    sort_by=arxiv.SortCriterion.Relevance
)

docs = list(client.results(search))

# print results
for i, doc in enumerate(docs):
    print(f"\nResult {i+1}")
    print("Title   : ", doc.title)
    print("Authors : ", ", ".join(str(a) for a in doc.authors))
    print("Summary : ", doc.summary[:500])