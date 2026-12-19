# Technical Specification

A daily Python job keeps an OpenAI vector store in sync with public English support articles. An assistant in Responses Playground searches the same store with File Search and cites the original articles.

## 1. Requirements

- Export every valid public English article as clean Markdown. The job requires at least 30 valid articles, including the YouTube guide.
- Index the Markdown through the OpenAI Files and Vector Stores APIs from Python. Log file and chunk counts.
- Re-scrape daily and upload only new or changed articles. Log added, updated and skipped counts.
- Package the job as a Docker image that runs once and exits. Schedule it daily on Render.
- The assistant answers "How do I add a YouTube video?" with `Article URL:` citations.

Non-goals: custom UI, HTTP server, separate database, deleting articles that disappear from the source.

## 2. Architecture

```mermaid
flowchart TD
    S[Render daily schedule] --> J[Docker job running main.py]
    J -->|Read public articles| Z[Zendesk API]
    J -->|Write temporary Markdown| D[Local articles directory]
    J -->|List files and index changes| V[Dedicated OpenAI vector store]
    P[Responses Playground] -->|File Search| V
    J --> L[Run summary on stdout]
```

Use Python 3.12 with pinned dependencies, including the OpenAI SDK. Keep orchestration in `main.py`, Requests pagination in `zendesk.py`, BeautifulSoup and markdownify conversion in `converter.py`, and OpenAI operations in `sync.py`. Keep delta comparison a pure function. `sync.py` receives the OpenAI client as a parameter so tests can pass a fake. Stay single-threaded and add no concurrency framework.

The job has one writer. Its only durable sync state is the file attributes of the dedicated store, so a fresh container needs no disk. Playground searches the same store independently.

## 3. Source and Markdown

**Fetch.** Read `https://support.optisigns.com/api/v2/help_center/en-us/articles.json?per_page=100&sort_by=created_at&sort_order=desc` ([Zendesk API](https://developer.zendesk.com/api-reference/help_center/help-center-api/articles/)). Follow `next_page` until it is null and deduplicate by ID. Abort before any write if the number of unique IDs differs from the response `count`. Do not assume a fixed page count or article count.

**Valid article.** Not a draft. `title` and `html_url` are non-empty after trimming. The converted body contains at least one non-whitespace character.

**Selection.** Index every valid article. The job fails if fewer than 30 valid articles exist or the [YouTube guide](https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns) (ID `360051014713`) is missing. A transport, schema or conversion error for an article marks that ID `failed`.

A managed ID (found in the store) with no valid source record, whether absent from the feed or invalid, is logged as `missing_from_source`. Keep its last good copy, never delete it automatically, and count it under `warnings`.

**Conversion.** Remove navigation, scripts, styles and ads. Preserve headings, lists, relative link targets, inline code and fenced code indentation. Convert simple tables to Markdown and keep the text of complex tables without a custom parser. Keep meaningful image alt text. Convert useful video embeds to links.

**Output and change detection.** Write `articles/<id>.md` as UTF-8 with LF endings and no timestamps. Upload it as `<id>.md`. Hash the exact saved bytes with SHA-256. This hash is the only change signal. Do not use Zendesk timestamps.

```markdown
# <title>

Article URL: <html_url>

<converted body>

Article URL: <html_url>
```

The trailing URL helps citations when retrieval returns a middle chunk. It does not guarantee one, so check citations manually.

## 4. Synchronization

Attach `article_id` and `content_hash` as attributes when creating the vector store file. Load every page of the store's files before any write and abort if that inventory is incomplete. Group managed files by `article_id`, including pending and failed ones. Only `completed` files count as usable copies.

Resolve in-progress copies found in the inventory first (poll each to a terminal status or the deadline). Then classify each article:

| State for an article | Action |
| --- | --- |
| In progress after the deadline | Mark the ID failed and recheck next run. |
| Failed or cancelled copies | Detach them, then re-classify. |
| A completed copy matches the current hash | Keep the oldest matching copy, detach every other managed copy of that ID, count skipped. |
| No completed copy | Submit the article. After it completes, count added. |
| Completed copies, none matching | Submit the replacement. After it completes, detach the old copies and count updated. |

Never detach the last completed copy of an article before its replacement has completed. A failed or timed-out replacement keeps the previous copy.

**Bounded groups.** The experiment measured about 17 seconds per file when each file blocks. Process the articles that need indexing in groups (initial size 8, adjust after measuring):

1. **Submit** each article individually: upload through the Files API, then call `vector_stores.files.create` with attributes and static chunking. A submission error fails only that ID.
2. **Poll** the submitted files one at a time with `vector_stores.files.poll(max_wait_seconds=120)`. A timeout fails that ID. It does not cancel server-side processing, so the next run sees the file in progress or completed.
3. **Finish** each completed file: observe chunks, then detach superseded copies.

Do not use `create_and_poll` or file batches. Batches may ignore per-file chunking settings.

**Writes.** Use a client with `max_retries=0` for upload, create and detach. Do not retry writes in the same run. A failed or uncertain write marks the ID failed and keeps the previous completed copy. The next run re-reads the inventory and reconciles duplicates without uploading an already indexed version. A cleanup failure after a successful index also marks the ID failed. Bound every request with a timeout.

**Cleanup scope.** Detach only this store's managed attachments. Never delete project-wide Files. Log each uploaded and detached file ID for manual follow-up. Do not scan the project for orphans.

### Chunk reporting

Use static chunking with 800 tokens and 100 tokens of overlap. This is a design choice, not a measured optimum. OpenAI documents no exact embedded chunk count, so report two labeled values and never call either one exact.

- `files_indexed`: attachments that newly reached `completed` in this run, independent of cleanup.
- `chunks_estimated`: for each such nonempty file, count tokens `n` with tiktoken `cl100k_base` and add `1 + ceil(max(0, n - 800) / 700)`. For example, 800, 801 and 1501 tokens give 1, 2 and 3.
- `chunks_observed`: best effort, from `vector_stores.search` for each newly indexed file.
  - Filter by `article_id`, `max_num_results=50`, `ranker=none`, `score_threshold=0`, `rewrite_query=false`. Follow pagination until `has_more` is false.
  - Count only result items whose `file_id` equals the newly indexed vector store file ID. Other copies of the same article must not be counted.
  - If a search call fails, pagination does not finish or no result belongs to the file, that file is unobserved.
  - The run reports the sum when every newly indexed file was observed, `unknown` if any was not, and `0` when `files_indexed=0`.
  - An observation failure never fails the sync and is never retried within the run.

Do not call the content endpoint for chunk counting.

**Experiment (temporary store, static 800/100, 7 documents: 6 synthetic, 1 real article).** `chunks_estimated` equaled the observed search count for 6 of 7. The 800-token synthetic document gave 2 observed against 1 estimated. Observed counts were identical across 5 queries and covered the whole text, but search is not documented as exhaustive. The content endpoint returned one item holding the full parsed text for every file, so it is not a chunk count. `usage_bytes` did not track chunk count.

## 5. Operation

**Modes.** `python main.py` runs one sync. `python main.py --export-only` fetches all valid articles, writes Markdown and prints the distinct export count for this run. It needs no API key and must not create an OpenAI client or read the store. `python main.py --create-store` creates a store, prints its ID and exits. The two flags are mutually exclusive.

**Configuration.** Read `OPENAI_API_KEY` (alias `API_KEY`) and `OPENAI_VECTOR_STORE_ID` from the environment. Sync fails with setup instructions if the store ID is missing. Never create a store implicitly. Provide placeholders in `.env.sample`. Keep real secrets out of Git, image layers and output.

**Docker.** Use `ENTRYPOINT ["python", "main.py"]` so flags can be passed. Exclude `.env`, `.git/` and `articles/` through `.dockerignore`. Set `TIKTOKEN_CACHE_DIR` and load `cl100k_base` during the image build so the runtime image needs no network for the tokenizer. Keep that cache readable by the runtime user.

**Retries and timeouts.** Bound every network call. Use urllib3 `Retry` for Zendesk GETs and SDK retries for OpenAI reads, honoring Retry-After. Chunk observation uses the client without retries. Stop the run immediately on an authentication or permission error (HTTP 401 or 403) from any OpenAI call, including chunk observation. Continue other articles after an isolated failure.

**Schedule.** Run the image as a Render Cron Job with schedule `0 0 * * *` (UTC).

**Logging and exit.** Log UTC time, article ID, action and error category per article. Always print the final summary, including on partial failure and when the run stops early. A run that stopped early appends `aborted=<category>` to the summary (`config`, `source`, `validation`, `inventory`, `auth`, `local_write` or `unexpected`). Never log exception messages, because SDK messages can echo parts of the API key or the response. Log the exception type, HTTP status and request ID instead. Count each valid article once across added, updated, skipped and failed. Exit 0 after a complete pass, including an unchanged run. Exit nonzero for any failed ID, incomplete inventory or configuration error. Warnings never change the exit code.

```text
2026-12-20T00:00:07Z summary added=2 updated=1 skipped=420 failed=0 warnings=0 files_indexed=3 chunks_estimated=8 chunks_observed=8
```

The values above are illustrative.

**Run artifact.** `docs/last-run.log` holds a sanitized copy of the latest successful cloud run, with its UTC timestamp and deployed revision.

## 6. Assistant and verification

Enable File Search on the job's store in Responses Playground with these instructions, verbatim:

```text
You are OptiBot, the customer-support bot for OptiSigns.com.

• Tone: helpful, factual, concise.

• Only answer using the uploaded docs.

• Max 5 bullet points; else link to the doc.

• Cite up to 3 "Article URL:" lines per reply.
```

**Automated checks (pytest with a fake client).**

- Delta: seed A and B. Change A, keep B, add C. Expect added=1, updated=1, skipped=1.
- Unchanged input: all skipped, zero uploads.
- Failed replacement: the previous completed copy remains. A later successful run converges to one current copy.
- Cleanup failure: the ID is failed and the next run converges without uploading.
- Interrupted replacement: an old copy and a completed matching copy exist. The next run keeps the matching copy and detaches the old one without uploading.
- Group isolation: one failed submission or timeout in a group does not affect the other files.
- Missing from source: a managed ID absent from the feed is logged as `missing_from_source`, keeps its copy and does not change the exit code.
- Chunk reporting: the estimate matches the vectors in section 4. Observation counts only results for the new file ID and returns `unknown` when search fails or is incomplete, without failing the sync.
- Golden output: converting a fixed HTML fixture produces the expected Markdown byte for byte and a stable hash. Conversion preserves headings, relative links and code blocks.

**Live checks.**

- First run on an empty store indexes every valid article, at least 30, including the YouTube guide.
- An immediate rerun skips every valid article with zero uploads and unchanged file IDs.
- Playground answers "How do I add a YouTube video?" with steps that match the source and a working `Article URL:`.