# Knowledge Sync

A daily job that keeps an OpenAI vector store in sync with a public help center, so a support assistant can answer from the latest articles and cite them. Design details: [docs/SPEC.md](docs/SPEC.md).

```mermaid
flowchart TD
    R[Render Cron Job] --> D[Dockerized Python job]
    Z[Zendesk API] --> D
    D --> M[Clean Markdown]
    M --> S[Hash-based delta sync]
    S -->|new or changed| V[(OpenAI vector store)]
    V -.->|file attributes| S
    P[Playground File Search] --> V
```

## How it works

- Each valid public English article becomes a Markdown file (`articles/<id>.md`). Headings, lists, links, code and tables are kept; navigation and scripts are removed. Real examples: [docs/samples](docs/samples).
- Each vector store file carries an `article_id` and a SHA-256 `content_hash` attribute. Comparing them with the current articles shows what is new, changed or unchanged, so no database or persistent storage is needed.
- A new version is indexed before the old one is detached. If indexing fails, the old version stays and the next run reconciles duplicates.
- Each run prints added / updated / skipped / failed counts and exits 0 only if nothing failed.

## Run locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q                      # fake OpenAI client; the first run downloads the tokenizer vocabulary
python main.py --export-only   # writes Markdown to articles/, needs no API key

cp -n .env.sample .env         # never overwrites an existing .env; set OPENAI_API_KEY as KEY=value, no quotes
set -a; source .env; set +a    # main.py reads the environment, not the .env file
python main.py --create-store  # once; put the printed ID in OPENAI_VECTOR_STORE_ID in .env
set -a; source .env; set +a    # reload
python main.py                 # one sync
```

Docker: `docker build -t knowledge-sync .` then `docker run --rm --env-file .env knowledge-sync` (runs once and exits). Both `OPENAI_API_KEY` (or `API_KEY`) and `OPENAI_VECTOR_STORE_ID` are required. If either is missing, it exits with code 2 and prints how to fix it.

## Daily job

A Render Cron Job runs the image at `0 0 * * *` UTC (07:00 GMT+7). The first run indexed all 399 articles in about 30 minutes (`added=399 failed=0`), and a repeat run skipped them all (`skipped=399`, nothing uploaded). The first scheduled run (07:00 GMT+7 on 20 Dec) did the same.
Log of that scheduled run: [docs/last-run.log](docs/last-run.log).

## Chunking

Static chunks of up to 800 tokens with 100 tokens of overlap help preserve context across chunk boundaries while limiting redundant text. This is a design choice, not a measured optimum.

OpenAI documents no exact embedded chunk count, so a run reports two labeled values: `chunks_estimated` (`1 + ceil(max(0, tokens - 800) / 700)` per file, tokens counted with tiktoken) and `chunks_observed` (search results for the new file, best effort). They matched per article on 8 of 8 articles in a live test and 6 of 7 documents in an earlier experiment, but the full run differed in total: 1,076 estimated against 1,103 observed (+2.5%). Neither is a guaranteed exact count.

## Assistant

In Responses Playground, enable File Search on the same vector store and use the [system prompt](docs/SPEC.md#6-assistant-and-verification). Sample question: "How do I add a YouTube video?" Tested with `gpt-5.4-mini`. 

<a href="docs/playground.png"><img src="docs/playground.png" width="640" alt="Playground answer to the sample question, with an Article URL line"></a>

## Trade-offs and limitations

- Articles removed from the source stay searchable. They are only logged as `missing_from_source` and never deleted automatically, so an incomplete feed cannot wipe the store.
- New versions are indexed before old ones are detached (availability first), so both can briefly appear in search. Removing a file from a store is eventually consistent.
- Interrupted uploads may leave unattached files that need manual cleanup. The log lists the IDs it saw.
- Images without alt text are omitted, and text that looks like an unknown HTML tag (for example `<your-key>`) is lost.
