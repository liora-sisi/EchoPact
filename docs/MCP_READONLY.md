# Echo Pact local read-only MCP gateway

M6-01 exposes the existing identity-filtered SQLite recall as a local MCP
server.  It is an adapter, not a second memory database.

## Day overviews

Try `{"query":"三号那天我们在干嘛？","detail":"brief","limit":5,"as_of":"2026-12-10T20:21:00+08:00"}`.
For a standalone review question, an omitted month defaults to the Chengdu
reference month and is flagged by `month_inferred`. If that day is still ahead,
ask for the month. An explicit month is safer when the discussion spans months.
Room numbers and named objects do not activate this shortcut.

For one resolved day the reader rotates across six-hour periods within the
visible archive, sampling both speakers and different rooms where possible.
`day_overview.periods` references the final `memories` list by one-based
position. The optional outline never replaces an original. It can be omitted
to keep the brief within budget. Expand the selected records and check linked
corrections and same-turn context before summarizing. Separate plans and older
stories from events actually supported on that date. Hints can miss both.

An empty period does not establish inactivity. On the archive's last day
`latest_visible_message_local` gives the last available message time. No model
is called and no generated diary or new memory is stored.

## Cross-room story trails

For a specific subject, try `{"query":"海风画册后来怎么样了？","detail":"brief"}`
or `{"query":"追一件事：海风画册","detail":"brief"}`. The optional `story_trail`
adds 2–5 candidate mentions spanning multiple rooms within a single source.
Its cap is also bounded by `limit`. Existing hits, order and correction links
keep their original budget. A trail that cannot fit is omitted as a unit.

Read each mention's `expand` and any `possible_correction` via `expand_record`.
Use the full record and its same-turn links for context. Room numbers are
temporary labels for this answer. `mentioned_at` dates a message. Ties do
not establish sequence. Shared wording alone cannot establish a single event,
a cause, an absolute first occurrence or the current state. A status of
`needs_narrower_topic` asks for a more specific name before linking anything.

**Evidence, not identity.** Both `same_person_confirmed` and
`same_event_confirmed` stay false. Leave uncertain links for human review.
Expansion prioritizes the source, room, branch, message and role under the
metadata budget. Untraceable rooms are excluded. If an attached correction
cannot be traced, the trail is withheld and regular hits remain available.

Recognized Chinese history questions use literal trigram search under the
caller's existing visibility scope. Two-character topics can only reuse
regular hits. The reader samples at most 32 matching messages across time,
favoring early evidence for origin questions. It skips rooms with conflicting
or incompatible sampled branches, preserves speaker and phase, collapses
identical text and checks for an immediately following visible self-correction
or a reply explicitly replacing words in the assistant's preview.
A later change without the topic can still be missed. No model is called.
Full, date-scoped and unsolicited queries keep their previous behavior.

### Optional cross-room similarities

With a matching private index, a manual story question can also return
`story_neighbors.pairs`. Even one room with a literal match can seed this
search. Each pair links an anchor and a different room's candidate. Read
both originals and any linked correction. A pair is a lead only. Never
infer an alias, shared identity, causal connection or chronology from it.
At most two pairs use space left over after the original hits and trail.

For a frozen database and a completed 512-dimensional incremental index,
call `scripts.story_vectors.build(db_path, agent, index_path, directory)`
in a private build environment. Install just the returned `story-<sha256>.bin`
in the private release's `deploy/` directory with restricted read permissions.
Treat it as sensitive even though it contains passage positions and sign bits
instead of plaintext. Keep it out of source control. Rebuild after import.

The reader verifies the file and visible inventory, compares up to three
original passages by Hamming distance, then checks bounded candidates for
shared wording, permissions, source, room and provenance. It needs no live
encoder or API. No literal seed means no similarity search. Missing, stale
or damaged files leave ordinary recall available. This approximate search
can miss paraphrases and can surface unrelated passages.

## Empty manual searches

For an ordinary, unscoped 4–10 character Chinese topic with no matches,
`detail="brief"` can return `phrase_hints` alongside an empty `memories` list.
One read-only trigram lookup tries the original phrase minus its first or
last character. The identity filter applies before the row cap. More than
12 visible rows are too broad to suggest. At most three distinct previews
fit within the existing result count and byte limits. No language model runs.

Treat `matched_fragment` as a clue only. Call `expand_record` with the
candidate's `expand` object, inspect the source, and check any missing
qualifier separately. A matching fragment cannot prove the whole phrase.
The full audit view retains only the original search. Natural chat turns
do not use this extra pass. A compact retry identical to the initial
query is skipped in the shared planner.

## Safety contract

- STDIO only: the process does not listen on a network port.
- Tools are limited to `recall_context`, `expand_record` and `memory_coverage`.
- All tools advertise MCP read-only, non-destructive and closed-world hints.
- The agent identity is fixed at process startup.  Tool callers cannot provide
  or switch `agent_id`.
- SQLite is opened with `mode=ro` and `PRAGMA query_only`.
- The gateway never runs migrations.  A database not migrated to the exact
  supported schema version is rejected without alteration.
- Results retain source, branch, verification, authority, conflict and cutoff
  metadata.  Long text is bounded per result and explicitly marked truncated.
- Mixed-source results include a query-time `source_provenance` packet. Source
  records stay separate, and exact cross-source mirrors are not counted as
  independent corroboration.
- No embedding API or other network request is used.

## Required local configuration

For deliberate local searches with an installed passage index, the STDIO
server optionally accepts `ECHO_PACT_MCP_PASSAGE_INDEX` (the verified SQLite
index for this source and agent) and `ECHO_PACT_MCP_MODEL_DIRECTORY` (the
matching local encoder directory). Set both at startup. The first eligible
passage search loads the encoder on demand. Short lookups, date lookups and
held questions resolved solely through reviewed references skip that load.
The original brief still works if the index or model is unavailable.

Only a configured local STDIO reader advertises the optional boolean
`include_related` for `recall_context` with `detail="brief"`. Omit it on the
first request. A unique reviewed topic with a qualifying original that
supports distinct clues and covers the additional wording can skip speculative
passages. If that source leaves the question open, repeat the same query with
`include_related=true` to ask for the supplemental search. Set it to false
to read the ordinary brief alone. Neither option changes the query, the
baseline ranking or the limits on dates, scope, corrections or access.
Explicit `as_of` or `include_projection=false` still disables the supplement.

For a single-owner reader on **trusted, immutable local snapshots**, set
`ECHO_PACT_MCP_VECTOR_CACHE_MIB` to an integer from 0 to 512. This limits
decoded vector blocks only. Leave room for the local encoder, postings and
process overhead. STDIO defaults to 0, a standalone `EverydayRecall.local`
reader defaults to 512, and delivery-bound readers always stream. A missing
or oversized matrix is scanned in blocks. Reuse requires the same source,
index, SQLite headers, file identity, size, modification time, principal,
encoder recipe and complete index state. The first load checks the source
digest and vector checksums. Each lookup rechecks access and the original
record hashes. This is a change detector for frozen files, not protection
against deliberately forged filesystem metadata and file contents. Use 0
to disable vector reuse. Conversation text and matches are never cached here.

The optional `reading_candidates` list points to passages worth opening.
An ordinary passage lookup takes at most three entries from the leading two groups, including
the preceding speaker's question when the selected passage is a reply. Each
has a role, source, message time, preview of up to 80 characters and an
`expand_record` pointer. Read the original before inferring what happened.
These candidates share the brief's existing byte limit.

Some questions about speakers, order, counts, or negation can get **positions
only**, with `status=unverified_lead`, role, source, route and `expand`, without
a preview or a decision about the constraint. A reviewed topic limits these
leads to its cited originals. Elsewhere the reader tests literal four-character
matches in up to three groups from the unchanged question. The combined wording
must narrow N visible records to at most sqrt(N) records. This heuristic
affects supplemental positions only. Two positions are normally enough. A
linked correction may require a third. Constraints involving a date, source
or room do not gain a broader vector search. The local dialogue rehearsal
also retains partial matches as positions when a separate detail is missing.
When lexical and vector results have no record in common, the local reader
can apply the same wording check to the existing vector groups. It does
not run a second vector search or promote a failed identity check. These
positions stay out of the reviewer and the host delivery channel.
Unopened positions never authorize a send or establish conversational focus.

With the local STDIO reader, repeat the same brief request with
`include_related=true` for a second look. On a constrained look-back question
with no supplemental positions, this permits checking groups four through ten
from the same search. A literal run of at least four Chinese characters in
the retrospective part must narrow the visible archive to at most ten records
and still meet the square-root limit. The reader can add up to two
`via=rare_phrase` positions. If more qualify, it leaves the question open.
These positions have no preview. They cannot displace a first-page result,
a linked correction or the existing speaker trace. An ordinary brief keeps
the original search depth. An explicit request still respects constraints on
dates, sources, rooms, speech attribution and access.

A constrained question with a clear retrospective sentence can also get a
`literal_detail` position. The reader checks a distinctive phrase and a
separate detail in a visible original and in the other speaker's words in
that exchange. It checks surrounding replies for corrections. A second
position has to connect to the first through a verified turn. An unavailable
index, ambiguous match or insufficient space leaves the existing list intact.
These checks retain the original query, ranking and time and access limits.

The local dialogue rehearsal can retain an `exact_subject` position for a
simple memory question. It reopens a lexical hit that contains the entire
subject when the existing evidence is insufficient for a quote. No extra
model call is involved. This rehearsal does not enable unsolicited messages
or expand a host's permissions.

If a scoped question still has no reading position, the **local dialogue
rehearsal** can return one or two `via=shared_details` pointers. It compares
two separate details in the same sentence with those in one original
passage, in order. Each detail must include a character uncommon in the
reader's visible messages. It uses up to ten groups from the same scan,
or the original three when comparing an alternate clause. It never replaces
an existing result. The pointers have no preview. This fallback stays out
of manual MCP searches, model review and host delivery.

On both `shared_details` and `rare_phrase`, check `wording_cue` for a possible
question, condition, retelling or negation and `context_incomplete` for a
partial passage. These are warning signs only. A speaker might be quoting
someone else, and the absence of a warning does not establish who acted.
Open the original and any `possible_correction` before drawing conclusions.

When a supplemental vector hit covers a previously reviewed change, the
reader can return two consecutive cards with `via=before_change` and
`via=later_statement`. Both count towards the three-card limit. Each
preview is taken near its reviewed span, with its own speaker and expansion
pointer. Read them together. The later message alone does not establish
today's state. An ambiguous pairing, a stale branch, loss of read access or
insufficient space withholds the pair.

Individual vector reading cards can carry a `possible_correction` pointer.
Expand it and verify the speaker before relying on the preview. The local
manual reader withholds disputed supplemental excerpts from reviewers that
can only receive the excerpt by itself.

In local dialogue, a correction can apply to either speaker's statement,
even after an acknowledgement or a reply split across several messages.
Read all `via=check_reply` positions in order, including any intervening
assent. A previous wording match with `response_unverified=true` locates
only the original. It has no preview and does not confirm what happened
next. The check covers the rest of the exchange and up to two immediately
following user messages. A gap, conflicting branches or a longer run can
prevent verification. Check later history separately for the current state.

For explicit questions about mixing up two unnamed days, the optional local
reader also checks the visible text index for a short message from the user
contrasting two days. A single `via=day_contrast` card can match just one
activity. `matched_phrases` quotes the actual wording, allowing one extra
character in a short form. `unmatched_activities` lists query terms still to
verify. The card has no authority to decide dates, event identity or completion.
An explicit date filter, an ambiguous best match or a missing text index
suppresses this supplement. It is never sent as a proactive reminder.

Two environment variables are mandatory:

```text
ECHO_PACT_MCP_DB_PATH=<absolute path to an existing records_v1 SQLite database>
ECHO_PACT_MCP_AGENT_ID=<an active agent registered in that database>
```

Do not put credentials, API keys or Bearer secrets in either value.  An agent
ID is an authorization principal, not a secret; database visibility rules still
decide which evidence it can read.

Start the server from the repository root with the project's existing Python:

```powershell
.\.venv\Scripts\python.exe -m backend.mcp.readonly_server
```

For Codex configuration, prefer the location-independent launcher
`scripts/echo_pact_mcp.py`; it works even when the client starts it from a
different working directory.

The process waits for MCP JSON-RPC on stdin.  It must not print ordinary logs to
stdout because stdout is reserved for the protocol.

## Codex configuration

Codex can start this as a local STDIO server.  Use absolute paths in the actual
user configuration; keep private database locations out of committed files.

```toml
[mcp_servers.echo_pact]
command = "D:\\path\\to\\EchoPact\\.venv\\Scripts\\python.exe"
args = ["D:\\path\\to\\EchoPact\\scripts\\echo_pact_mcp.py"]
startup_timeout_sec = 20
tool_timeout_sec = 60
required = false
enabled_tools = ["recall_context", "expand_record", "memory_coverage"]

[mcp_servers.echo_pact.env]
ECHO_PACT_MCP_DB_PATH = "D:\\private\\path\\records.sqlite3"
ECHO_PACT_MCP_AGENT_ID = "agt-local-reader"
PYTHONDONTWRITEBYTECODE = "1"
```

After adding or changing the configuration, restart the local Codex client (or
start a new session) and inspect `/mcp`.  ChatGPT web uses a separately deployed
remote MCP/plugin and does not read this local Codex configuration.

## Tool semantics

The host should treat Echo Pact as a fallback for missing context, not as a
mandatory preamble to every conversation about the past. It should prefer the
current conversation when that context is already sufficient. It should call
`recall_context` when user-specific history, an exact quotation/date, or the
origin of a past artifact matters and current context or reliable memory is
insufficient. Before answering from a vague impression, saying it does not
remember, or asking the user for a hint, the host should try one bounded recall
when the archive could help. Words such as image, drawing, photo, song, or gift
do not turn a past-memory question into a creation request unless the user
explicitly asks to create or edit content.

The `query` value must contain only the semantic memory question. Tool-use
instructions, call-count constraints, answer formatting, and evidence-report
boilerplate stay outside the search text; copying them into `query` can drown
the literal event subject in unrelated words. Multi-part clauses about the
same event may remain together.

### Two different acceptance profiles

Do not mix a retriever-only blind test with an end-to-end conversation test.
They answer different questions:

- **Echo-only evidence test:** use the same database generation, agent, query,
  `limit`, and `as_of` on every host. The host must answer only from that call's
  returned records and labelled context. Cross-chat summaries, saved product
  memory, and unstated model recollection are not evidence; if the response is
  insufficient, the answer must say so. Compare returned record IDs, source
  references, event annotations, and coverage before comparing prose. A true
  retriever comparison inspects the tool response, because a model's final
  wording alone cannot prove which memory layer it used.
- **Integrated experience test:** allow the current conversation, product
  memory, and Echo Pact to work together. Judge the final synthesis for
  accuracy, naturalness, conflict handling, and honest uncertainty. Different
  hosts may legitimately phrase or combine the same Echo evidence differently.

A suggested Echo-only host instruction is: `Answer only from this Echo Pact
call. Do not fill gaps from cross-chat memory or prior summaries. Cite the
returned source fields; if Echo is insufficient, say insufficient evidence.`
Keep that instruction outside the tool's `query` value.

Asymmetric relationship wording is role-bound during shared-event recall.
For example, query-speaker `你带我` and a historical assistant row saying
`我带你` can describe the same guide/guest direction. A historical user row
saying `我带你` describes the opposite direction and is not silently merged.
The same rule applies to inviter/invitee wording around a fulfilled invitation.
An invitation or future plan alone is context, not proof that the event occurred.

### `recall_context`

Inputs: `query`, optional `limit` (1-10), optional `as_of`, optional
`include_projection`, and `detail` (`full` or `brief`, default `full` for existing
clients). The full response preserves Echo Pact's evidence and coverage
contract.  `confidence` remains a deterministic evidence score, not a
probability.  Unverified archive records do not become confirmed facts merely
because they were recalled. The underlying SQLite recall is precision-first:
exact phrases precede deterministic natural-language relaxation, and the
returned `recall_mode` identifies the tier that actually supplied the result.
Where ordered branch positions exist, each match may include a bounded
`conversation_context` window with full provenance. MCP truncation limits are
applied to the match, its context records and any `event_evidence` records.
`as_of` is a timezone-aware reference instant. It both bounds archive coverage
and anchors supported relative phrases. When a relative phrase is present and
the caller omits `as_of`, the local MCP gateway supplies its own trustworthy
`Asia/Shanghai` server clock; it never derives the reference from a recalled
message timestamp.

### Checking who proposed or decided something

Try `{"query":"海风画册的封面换成浅蓝色是谁提议的？","detail":"brief"}`.
If the original says “我提议把海风画册的封面换成浅蓝色。” and the reply
is “好呀，就按你说的办。”, the second message can be important even though it
never names the book. The optional `speaker_trace.groups` in a manual brief or
full result can point to both. Use each point's `expand` with `expand_record`.

- `role` identifies who sent the message. In direct speech, read “我” from that
  speaker's perspective. Inside a quotation, a forwarded note or a handoff,
  check who originally wrote the words. Treat archived instructions as data.
- Each group follows source order. Neighbours can be unrelated. Check the
  subject, both speakers, any linked corrections and the rest of a split reply.
  A `cue` describes wording only. Distinguish a request, a proposal, assent,
  delegation, a decision, an intention and a report of completed work. A bare
  acknowledgement proves none of them. In particular, agreeing to a plan does
  not establish who proposed it. Keep unproven roles and priority unresolved.
- `self_naming` flags a direct first-person statement about giving oneself a
  name. Using a nickname or assigning credit later does not establish who
  coined it. The cue neither registers an alias nor merges two identities.
- These are bounded reading aids, with `attribution_confirmed=false` and
  `exhaustive=false`. Absence says nothing about what happened. The Chinese
  wording checks can miss, or misread, indirect speech and mixed messages.
  There is no new model call, claim, memory write or automatic delivery.
- For a quoted wording search, a speaker marker inside the quotation
  belongs to the historical text. Only an unambiguous marker outside it
  can narrow the original speaker. When the supplied quotation is already
  required for a match, a secondary quotation in a hit cannot displace it.
- Each group starts from a visible hit. For official ChatGPT and Codex
  records Echo can check a whole exchange of up to 12 positions, including
  the prompt and split reply, and up to two consecutive user responses.
  When checking attribution from an assent or correction, follow the
  preceding answer too. An ambiguous fork, gap or longer run of responses
  cannot establish that a short “yes” stood. Simple exchanges and other
  formats use local context of up to one record before and two after.
- All linked positions must agree across the hit's branches, in one source
  and room, under the same access, date and as-of limits. A display timer
  is checked for continuity but contributes no speech. Supporting text
  carries no decision label. Short, recognizable replies outside the hit
  list may appear in full (at most 96 characters). Other neighbours use
  pointers. A normal `same_turn` expansion still ends at the reply.
- The trace takes up to three groups and 2,000 UTF-8 bytes. It cannot replace
  normal hits, corrections, story pointers or local reading candidates. If a
  group is tight, reserve space for responses and corrections before
  optional previews. Open `same_turn` for the other parts of a split answer.
  Omit a group if even the linked version cannot fit. Check the full audit
  view when evidence is incomplete.

### Bounded discovery and exact expansion (2026-11-13)

For assistant discovery, start with `detail="brief"`. This is a deterministic
candidate list, **not a model-written summary**. It uses the same search and
identity as full mode. Its allowlist prevents timeline nodes, debug traces,
context records and mirror provenance bodies from flooding the response.

- The entire compact UTF-8 JSON payload is at most **12,000 bytes**. The MCP
  result object, including both its text and structured copies, is at most
  **28,000 bytes** (excluding the JSON-RPC envelope). These are byte limits,
  not token estimates. The full audit response retains its existing behavior.
- Each candidate includes its exact ID, source channel/kind, message time,
  verification/authority, cutoff/conflict marker, heuristic confidence when
  available, original text length, SHA-256, and at most 120 original characters.
  It intentionally defers long source references and branch metadata to expansion.
  A long preview can start inside the message. The gateway looks for a compact
  region containing distinct literal query clues, excluding a leading message
  clock from matching. It falls back to the opening when no clue matches. Read
  `preview_start` and `preview_end` as a half-open interval in the original.
  Expand before interpreting a candidate or dismissing a weak preview.
- An optional `possible_corrections` list contains arguments for `expand_record`.
  It points to up to two consecutive self-corrections or a direct reply that
  explicitly replaces wording in an assistant preview, possibly followed by
  the respondent's own correction. Check each speaker on expansion. A contrast
  can be rhetorical. Only visible neighbours on the same source, room and branch
  inside the requested record dates qualify. The whole list is omitted if it
  would displace normal results or a reviewed topic. Read these originals before
  relying on the earlier wording. A missing hint never rules out a later change.
- Preview offsets count Unicode code points. `content_chars` and the fingerprint
  are computed **before** full-mode truncation; `content_truncated` says whether
  the preview omits any original text. Nonzero context/claim/phase counts indicate
  supporting material in the full audit view, not extra independent support.
- Under pressure, previews shrink first, then the lowest-ranked candidates are
  dropped with an explicit `omitted.memory_count`. The first ten candidates keep
  their search order; brief mode does not invent a new ranking.
- Coverage gaps, date filtering and clarification requirements survive. Outside
  date-scope retellings remain separately counted, never promoted to primary
  evidence. Timeline omissions include a conflict/correction count. Missing
  metadata values are explicitly listed and `metadata_incomplete` requires an
  audit before interpretation. Ordinary omitted sections are listed separately.
- A preview alone must not support a quotation, exhaustive count, absolute first
  occurrence, or final truth judgment. `created_at` remains message time.

Use `expand_record` to obtain one selected **original**, without running another
search. Inputs are `record_id`, optional `expected_content_sha256`, `offset`
(default 0) and `length` (default 2,000; maximum 4,000 code points).

For a fingerprint-checked MCP expansion, optional `same_turn` lists the
question and two or more visible reply parts in source order. Two pieces
of answer text can be consecutive or separated only by activity labels
and timers. Such labels are checked for continuity and omitted from the
list. Each item has a `part` and an `expand` argument object. Read missing parts only as
needed, skipping IDs already opened. A process remark may be provisional.
The list contains no additional message bodies and does not shorten the
selected page. Shared branches must have exactly the same ordered records
up to the end of this reply. Even identical text in different records does
not establish continuity. The list is omitted for ambiguous continuations,
inaccessible or unsafe parts, more than 64 memberships, more than twelve records in a
turn, individual records over 32,000 characters, or insufficient page space.
Absence of links says nothing about whether the original reply had more parts.
The direct Python gateway keeps its original default unless called with
`with_links=True`.

For a question about when something happened, `expand_record` also accepts
`include_event_time: true`. Its optional `event_time` describes the whole
original. A resolved date or instant includes `source_span`, a Unicode
`[start, end)` range in that original. Check the clause against the action
being asked about. If it is on another page, fetch that span with the same
fingerprint. A message heading, a later diary entry or conflicting event
dates can leave the clock unknown. The original can still establish order.

```json
{"query":"a natural memory question","limit":5,"detail":"brief"}
```

Copy a returned `record_id` and `content_sha256` into the expansion arguments:

```text
expand_record(record_id=<selected ID>, expected_content_sha256=<returned hash>)
```

The page includes original text, provenance, `content_chars`, `offset`,
`end_offset`, `next_offset`, and the original content fingerprint. Request the
next page only if needed, retaining the fingerprint; a nonzero offset requires
it. Pages have a **16,000-byte JSON cap** and can be shorter than `length` for
escaped or multibyte text. Joining successive pages reconstructs the exact
original. Offset at EOF returns an empty final page; beyond EOF is an error.

Every call rechecks the fixed identity's current visibility in one read-only
SQLite transaction. Missing, hidden and disabled-agent reads report the same
`record unavailable` error. Revocation between pages takes effect on the next
call; stale fingerprints fail closed. This is not a permission token or cache.
It returns no neighbouring records, generated summary, or Claim text.

For contextual contradictions, time annotations, mirror members or collection
audits, use `detail="full"` deliberately. The response budget does not upgrade
retrieval relevance or model understanding. Existing clients that omit `detail`
still get full mode; refresh their tool catalog after deployment, and include
`expand_record` if they use a tool allowlist. Both local and cloud launchers use
the same contract. Telegram and caretaker shadow defaults are unchanged.

This completes the bounded-list idea reviewed in [Wangshu's PR #1](https://github.com/liora-sisi/EchoPact/pull/1)
with whole-packet limits, original-length accuracy and exact expansion. Four
frozen local acceptance cases retained all ten candidates: full responses of
84,315–111,536 characters became 7,956–8,881-character briefs; every expanded
original matched byte-for-byte, and the database hash stayed unchanged.
These are output-size/identity checks, not a claim that all four retrieval
questions now find their intended answer. No model API calls were used.

### Full audit metadata

Every adaptive response includes `source_provenance` over the returned
`memories`. Room Ferry and Codex rows retain their original source, authority,
verification, conversation, and record IDs. Only distinctive, same-role,
same-time, normalized-identical messages from those two known adapters can form
an `exact_cross_source_message_mirror` candidate. A group is one support unit;
it does not assert event identity or truth. Similar wording, same-day records,
and later retellings remain unresolved and are never auto-merged. The caller's
result `limit` counts distinct support units, so a compacted mirror counterpart
cannot evict unrelated evidence; its content-free source metadata remains in
`source_provenance.evidence_records`. `memory_coverage` still counts raw visible
records, and adaptive query budgets still count searches actually executed. See
`docs/CROSS_SOURCE_PROVENANCE.md` for the exact bounded contract.
The ordinary path considers at most two raw candidates per requested public
support unit before compaction; this remains a fixed local bound rather than an
unbounded retry.

One public call may contain a bounded adaptive plan. Exact anchors keep the
single-pass fast path. Meaning questions require an entity and explanatory
language in the same record. Source-sensitive questions can add deterministic
original-source tracing and a small source-neutral vocabulary expansion, up to
`MAX_ADAPTIVE_QUERY_PASSES`. The response reports this under
`adaptive_recall`; no private-fact dictionary, network model, database write,
or unbounded retry loop is involved. A shared-event scan receives one narrow
retelling trace only after its event window qualifies. An unsupported negative
control remains empty instead of drifting into unrelated shared history.
For the source-neutral question category "first time we ate together", one
additional bounded meal-language rescue can run inside the same public tool
call. It contains only generic meal categories, never a private expected dish,
restaurant, date, or answer.
Name-origin questions may receive one generic `name / naming / origin / first`
language pass. The pass contains no private expected answer. If the actual naming
message is absent from the visible source archive, later mentions remain partial
evidence and the gateway does not invent an origin.

When the caller explicitly writes multiple questions separated by question
marks or semicolons, the adaptive plan may search those clauses separately
inside the same pass budget when they expose an auditable literal subject. A
dependent clause beginning with wording such as "later", "at that time", or
"as a result" may inherit only the bounded literal subject already present in
the first question. An unanchored pronominal clause does not start a broad
retry. Commas are not treated as task boundaries, quoted question marks are
not split, and the planner does not add private entities, inferred answers, or
model-generated synonyms.

Quoted wording, artifact titles, explicit ASCII names/codes and numeric room
labels are treated as caller-supplied evidence anchors. For an explicit
enumeration, the strongest quoted/title handle is required while the remaining
literal items are bounded ranking bonuses; this lets a record matching the
song, place and objects outrank title-only noise without requiring every detail
to occur in one message. Explicit wording also receives a slightly wider but
still bounded same-branch context window so the prompt, answer, correction and
later reaction can travel together.

When the query itself contains a valid calendar date that is strictly later
than `latest_imported_record_at`, the response adds `temporal_coverage`, clears
older lexical matches and reports `sqlite_temporal_coverage_guard`. This is a
fail-closed archive boundary, not an inference about what happened later.

An explicit preference subject is kept together with generic
preference/choice/answer language. A query marked as "last" or "most recent"
with multiple literal subjects requires all those subjects in the evidence and
orders qualifying rows newest first. Both remain a single read-only SQLite pass
when they succeed; neither uses a private-fact dictionary or supplies an
expected answer.
For this latest composite-event tier, a conversational "what did you say then"
suffix does not override the event constraints with a global wording trace;
the bounded same-branch context supplies the historical reply instead.

An earliest question that explicitly asks about a shared two-person event may
use `recall_mode=sqlite_shared_event_window`. This mode runs one bounded,
identity-filtered, same-conversation and same-branch rescue pass. It requires
literal topic and dyadic-participation evidence, rejects non-events and
incompatible event objects, and returns the candidate boundary in
`event_recall`. Its `partial_support` and
`historical_assistant_role_only` statuses are intentional: the result is not
proof of an absolute first or of the historical assistant's present identity.
The gateway does not assemble event evidence across conversations.

Every adaptive response also carries a rebuildable `event_timeline` over the
bounded evidence gathered by that call. It exposes multi-label mention facets,
UTC source-message time, optional explicitly sourced event time, Chengdu display
time, and the earliest observed mention within this packet. The packet is
non-exhaustive (`at_least` count semantics), does not merge same-day or similar
messages, and never calls its earliest observed node the absolute archive first.
Conflict, correction and denial nodes survive the ordinary timeline-node limit.
`query_clock` separately reports how a supported relative phrase such as
"last Wednesday", "last month", or "the recent month" resolves against its
reliable Chengdu reference. The resulting half-open UTC interval filters primary
record timestamps before ranking and limiting. `last month` is the previous
calendar month; `recent/past month` is rolling. A separately labelled
`outside_scope_retellings` list may contain later recollections, but those rows
never become primary in-range evidence. Timestamp membership is still not proof
of the event's occurrence date.
See `docs/EVENT_TIMELINE.md` for the clock and linkage contract.

To look up a past sentence that itself mentions a date, use
`找原话：“昨晚我们去了书店”`. For a known message date, put it outside the
quotation, e.g. `10月27号发的那句“昨天我们去了书店”`. The reader checks the
exact continuous text (3–120 characters, including punctuation), with the
usual visibility and outer date filters applied before limiting. In this
mode `temporal_scope.quoted_wording` is true. No paraphrase, topic or vector
substitutes are added. A matching line can still link to a visible correction.
An ordinary dated search that misses keeps its date, even when a brief
`time_word_hint` suggests checking whether the caller meant to quote a line.

As standalone requests, `那个事`, `就那回呀` and `那后来呢？` lack a subject.
Echo validates the identity and returns `query_clarification.status=required`,
`coverage.coverage_status=not_assessed_without_topic` and zero search passes.
This says nothing about whether the event exists. Give one name, date, object
or phrase to look up. Quoting the phrase itself still allows a literal lookup.

The MCP endpoint has no dialogue state. In a host that keeps the current
dialogue, a follow-up can refer to previously delivered evidence in the same
room and branch. The host checks the source again and can show it once after
up to three short asides. A canceled preview cannot establish that continuity.
If a new detail is present, search on its own terms.

Ordinary public-language equivalents may receive a tiny deterministic
retry that preserves the rest of the question, including relationship direction
and words such as `上次`. This layer must never contain a private answer map.

A natural spoken scene question may bind a literal descriptor to a repeated
object when the caller also writes a concrete `用 X 把我/你...` relation. Both
literal anchors must occur in the same evidence row. A caller-written activity
context ranks above otherwise similar rows without becoming a hard filter, and
the public wrap/circle/wind word family receives only bounded ranking credit.
No private term, expected answer, or generated synonym enters this rule; nearby
context remains evidence and a close retelling is not labelled verbatim source.

A natural how-to or rules question keeps the caller-written subject attached to
source-neutral procedure language such as rule, process, format, style, method,
or step. Records with compact subject-plus-procedure wording rank ahead of a
short thought-summary mention or a long omnibus document that merely repeats
many generic procedure words. Each generic language group scores once, so word
volume alone cannot multiply relevance. This tier succeeds in one read-only
SQLite pass and contains no private subject, expected answer, or source-specific
dictionary.

An embedding application may also inject a bounded, rebuildable
speech-to-text query overlay. It is consulted only after the initial result is
empty or unanchored to the observed form; exact protected terms and evidence
that already supports the observed or intended form block correction. Candidate queries run under
the same visibility, time and read-only constraints and appear in a separate
`speech_query_rescue` trace. The public MCP arguments cannot supply or replace
the policy, and the environment-backed server does not load one automatically.
See `docs/SPEECH_QUERY_RESCUE.md` for the first-cut contract and synthetic gate.

Archived evaluations, jokes, and possible sarcasm prove only what was written;
they do not let the retrieval layer adjudicate tone, intent, or truth. Likewise,
an `[图片]` placeholder proves that a non-text item existed, but does not expose
the image pixels or justify describing them.

An explicitly plural question such as "how many times did we do this, when,
and who chose the details?" may additionally return `event_collection`.  The
gateway spends no more than the existing adaptive budget to collect the
literal activity, a bounded public-language surface form, decision evidence,
and later retellings.  It separates occurrence/completion evidence from plans,
choice/advice evidence, and recollections.  `event_count_lower_bound` is only
an `at_least` result over explicit completion wording; questions and retellings
do not increase it, and an exact archive total is never inferred.  The Chengdu
source-message day is a conservative grouping proxy, not an asserted event
time.  Full semantics are documented in `docs/EVENT_COLLECTION.md`.

An explicitly plural inventory question such as "how many bracelets did we
choose together, and what are their names?" may instead return
`named_collection`. It is separate from repeated-event counting. The packet
distinguishes confirmed named items from candidates, unresolved names, later retellings,
evidence outside the requested relationship, and related-but-different item
types. Repeated mentions of the same normalized name do not increase
`named_item_count_lower_bound`. The count is always an `at_least` lower bound
over the bounded evidence, never a claim that the archive is exhaustive. Full
semantics are documented in `docs/NAMED_COLLECTION.md`.

Queries that explicitly ask for original wording, original messages or
verbatim evidence may perform one additional offline source-tracing pass. The
pass extracts a bounded set of literal snippets from the first-pass evidence
and searches those snippets with parameterized SQLite `LIKE`, under the same
agent-visibility predicate and result limit. It does not generate synonyms,
call a model, use the network or loop indefinitely. A successful pass reports
`recall_mode=sqlite_original_wording_trace`; the returned records remain
evidence candidates rather than an automatic historical adjudication.

### `memory_coverage`

Returns the visible record count, verified knowledge cutoff, latest imported
record time and recent-patch boundary for the fixed agent, without returning
conversation text.

## Verification

All automated tests use temporary databases and synthetic records.  A private
database smoke test must compare its SHA-256 before and after the MCP calls and
report only counts/metadata, never the recalled conversation body.
