# E-shop /  email bot (project)

Categorizes the 274 customer emails in `data/emails.csv` and answers simple ones with a command-line chatbot.
The chatbot either writes a reply for the customer or a system message for a customer-care (CC) agent.

Deliverables: `emails_categorized.csv`, `analysis.ipynb`, `flow_diagrams.png` / `flow_diagrams.pdf`, `chatbot.py`, this README, `requirements.txt`.

Numbers in this README come from `emails_categorized.csv`, the outputs saved in `analysis.ipynb` and `pytest` output.

## 1. Categorization approach

Three steps:

1. **AI topic discovery.** `discover_categories.py` sends all 274 emails to the LLM in one request and asks for 6–10 request types with definitions, example ids and approximate counts. Raw output: `data/discovered_topics.json`. The model proposed **7 topics** and left **9 emails unmatched** (ids 23, 51, 66, 107, 132, 184, 208, 228, 243). All 9 are spam or phishing; all 9 ended up in `non_customer`.
2. **My review.** I read the proposed topics and their examples and fixed the final list in `src/taxonomy.py` (8 categories, one-line definitions, tie-break rules for emails with two intents). Changes against the proposal:
   - `order_cancellation_modification` was split into `order_cancellation` and `order_modification`: cancellation has an API (an action), modification does not (escalation);
   - `non_customer` was added for spam and scams (the 9 unmatched emails) together with partnership, sponsorship and wholesale requests (the proposed `business_partnership`). None of them gets a customer reply.
3. **Classification.** `categorize.py` labels every email with the LLM classifier (`src/classifier.py`): the email is wrapped in `<email>…</email>`, the answer must be JSON that matches a Pydantic schema, invalid answers are sent back with the error, max 3 attempts. If no LLM is configured or it fails, a keyword classifier (rules) is used; when the rules are unsure the email gets no category and is escalated.

Result (`emails_categorized.csv`, all 274 labelled by the LLM, 0 `unknown`):

| category | emails | share |
|---|---:|---:|
| product_question | 56 | 20.4 % |
| order_status | 41 | 15.0 % |
| complaint | 38 | 13.9 % |
| general_faq | 35 | 12.8 % |
| return_refund | 34 | 12.4 % |
| order_cancellation | 24 | 8.8 % |
| order_modification | 24 | 8.8 % |
| non_customer | 22 | 8.0 % |

**Gold set.** `data/gold_labels.csv` holds 40 emails I labelled by hand. I sampled them at random with `pd.read_csv('data/emails.csv').sample(n=40, random_state=42)` (recorded in commit `a901dd8`). I labelled the 40 emails myself, following the category definitions and tie-break rules, without seeing model output. The commit order shows this: the labels were committed in `b262f9d` ("data: label gold set", 20:42) before `7fc2df0` (21:26), the commit where `categorize.py` first produced model labels.

Agreement on the 40 manually labelled emails (`analysis.ipynb`, section 3):

| | LLM | rules-only |
|---|---:|---:|
| gold: same label as mine | 40 | 32 |
| gold: different label | 0 | 1 (id 233) |
| gold: unknown (escalated) | 0 | 7 |
| all 274: unknown | 0 | 73 (26.6 %) |

- LLM: 40/40, 95 % Wilson interval **91.2 %–100 %**. This is agreement on a small sample labelled by one person, with categories designed on the same dataset. It shows the LLM follows the taxonomy; it does not prove it will be right on new emails.
- Rules-only: the keywords were tuned on this same dataset, so these numbers are optimistic. Most of its misses are `unknown` (escalated to an agent), not wrong labels. Where it does decide, it agrees with the LLM on 192 of 201 emails.

## 2. Why these categories

- The categories follow what the bot can **do** with an email, not only the topic. Each category maps to one handler in `src/responder.py`:

| category | what the bot does |
|---|---|
| order_cancellation | calls the orders API (only with guards, see Design decisions) |
| return_refund | return template (address + "Vratka") + optional verified FAQ answer |
| complaint | complaint template (address + "Reklamácia"); repeat complaints are escalated |
| general_faq | verified FAQ answer, otherwise escalated |
| product_question | health questions → advisor/doctor template; others escalated (no product catalog) |
| order_status | escalated (no order-status API) |
| order_modification | escalated (no order-modification API) |
| non_customer | spam: no action; partnership/sponsorship/wholesale: forwarded to a human |

I chose the categories by what the bot can do with an email: cancel it through the API, answer it with a template or a verified FAQ entry, or escalate it. Every category leads to one handler.

- I split cancellation and modification because cancellation is automated and modification needs a human.
- I kept order status as its own category because it is the second largest group (41 emails) and is blocked only by a missing API. When that API exists, only this handler changes.
- `non_customer` collects spam and partnership requests. None of them needs a customer reply; inside the category `src/responder.py` separates spam (10 emails, no action) from partnership requests (12 emails, forwarded to a human).
- 8 categories is inside the 5–8 range the assignment expects. The smallest category has 22 emails.

## 3. Edge cases found

| id | email (short) | what happens and why |
|---|---|---|
| 96 | "Obj. 81547 ZRUŠIŤ IHNEĎ! Zle som vyplnil adresu!" | Says "cancel" but the reason is a wrong address. Saved LLM label: `order_modification` → escalated. The rules label it `order_cancellation`. A different LLM category for 96 was observed once during a manual LLM-mode run on 2026-10-30 (not stored in the repo). Even when the label is `order_cancellation`, the change-word guard escalates instead of cancelling (`test_cancel_or_change_guard`). |
| 199 | "Obj 58716 ZRUŠIŤ! Zadal som zlú adresu dopravy, nedá sa zmeniť?" | Same pattern: cancel or change. LLM: `order_modification`; rules: unsure. Covered by the same guard and tests. |
| 4 | two orders by mistake, 66481 and 66482, "cancel one of them" | Two order numbers → escalated; the bot never chooses which order to cancel. |
| 68 | cancelling an order a friend placed on the sender's name | `order_cancellation` without a number → the bot asks for the order number. It cannot check who owns the order (see section 5). |
| 129 | "Objednávka pre právnickú osobu" | "právnická osoba" = legal entity, not a lawyer. The legal regex matches `pravnik*`/`pravnici`, not `pravn*`, so this is not escalated as legal. Cost: feminine "právnička" is missed. |
| 46 | "Už som stratil trpezlivosť" | Anger phrase with reversed word order; the anger regex accepts both orders. |
| 118 | fitness centre asks about wholesale cooperation | `non_customer`, but not spam: forwarded to a human, no customer reply. |
| 69 | wants to return a gift package ("darčekový balíček") | e-shop says returns do not apply to "darčekové položky". It is not clear whether a purchased gift package counts. Category `return_refund`, but a `darček*` word stops the return template: agent message "return of a gift item", a human decides (`test_gift_return_goes_to_agent`). |
| 233 | "Už 4 dni žiadna zmena v stave" | Order status. The rules match "zmena" and say `order_modification` — the only wrong rules label on the gold set. The LLM labels it `order_status`. |
| 1 | "UŽ TÝŽDEŇ ČAKÁM NA OBJEDNÁVKU 68247! ČO SA DEJE???" | Angry, but order status → agent message only. The calming phrase is part of customer replies, so it is not used; the agent message is marked `[angry]`. |
| 21, 208, 268 | "10000 návštevníkov", "50000 EUR", "15000 followerov" | 5-digit numbers that are not order numbers. A number followed by a unit or amount word is skipped (`src/extract.py`, `tests/test_extract.py`). |
| — | `language` column | Always `sk`, also for the English and German spam (ids 107, 243, 267). The LLM detected another language for 5 emails. The column is not used. |

## 4. What I would change with more time

- A second annotator and a larger gold set, to measure agreement between annotators.
- A fresh labelled sample, to measure accuracy on emails not used to design the categories or the rules.
- A native Slovak speaker to review the reply templates.
- A comparison of the LLM classifier with an embeddings + clustering approach.
- Periodic re-checks of FAQ facts, using the `checked_on` date of each entry.
- More languages: some spam is in English and German.

## 5. What the system needs for the chatbot to handle more

- **Customer identity check.** The bot does not verify who is writing: anyone can cancel any order by writing its number (see id 68). This is the biggest gap. Production needs a check that the sender owns the order (e.g. the sender address matches the order's email).
- **Order-status API** (tracking, shipping date): `order_status` is 41 emails, all escalated now.
- **Order-modification API** (address, items, payment): 24 emails, all escalated now.
- **Product catalog** with verified facts: 37 of 56 `product_question` emails need it (the other 19 have a health flag and get the advisor/doctor template).
- **Email thread context.** The bot is single-turn: when it asks for an order number, the customer's answer arrives as a new, unrelated email.
- **More verified FAQ answers** and one agreed return/complaint process (see "What is mocked or unverified").

The notebook (section 5) estimates which segments can be resolved now: `order_status` + `order_modification` = 65 emails (23.7 %) need a new API.

## Observed behaviour of the orders API

I tested the live mock endpoint on 2026-10-30. It differs from the assignment's description:

- Every response is a **302 redirect followed by HTTP 200** with the JSON body, errors included (`ORDER_NOT_CANCELLABLE`, `ORDER_NOT_FOUND`, `UNAUTHORIZED`, and `MISSING_ORDER_NUMBER` for an empty number). The documented 400/404/401 are not sent. The client must follow redirects (`requests` does by default).
- JSON bodies have the fields described in the assignment.
- Answers are **stable per number**: repeated calls with the same number give the same result. `cancelled_at` is the time of the call.
- Numbers outside the assignment's examples also get outcomes: 45726 → success, 66481 and 53268 → not cancellable (`received`), 12345 → not found.
- **69743** returns `ORDER_NOT_CANCELLABLE` with `current_status: pending_payment`, although the assignment lists it as a successful cancellation and `pending_payment` as cancellable. The bot treats this as an unexpected status and escalates it to an agent (`test_pending_payment_not_cancellable_is_escalated` in `tests/test_orders_api.py`).
- Every success had `refund_amount` 45.99, for different orders. This is a property of the mock: the bot shows the amount as the API returns it (see "Design decisions").

Therefore `src/orders_api.py` decides the outcome **from the JSON body only** (`status`, `error_code`). The documented 400/404/401 codes are still mapped, in case the endpoint is fixed. `tests/test_orders_api.py` covers both the observed (200 + error body) and the documented status codes. Timeout, 5xx, a non-JSON or unexpected body → error → escalated to an agent.

## How to run

Python 3.11+.

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows   |  source .venv/bin/activate  # Linux
pip install -r requirements.txt
copy .env.example .env              # Windows   |  cp .env.example .env       # Linux
```

**Without an LLM** (no key needed):

```
python chatbot.py --rules-only                 # interactive: paste an email, finish with an empty line, "exit" quits
python chatbot.py --rules-only --text "..."    # one email
pytest -q                                      # no network, no LLM
```

If `LLM_BASE_URL` and `LLM_MODEL` are empty, `chatbot.py` also runs in rules-only mode. Cancellation needs `ORDERS_API_URL` and `ORDERS_API_KEY`; without them a cancel request is escalated.

**With an LLM:** fill `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` in `.env` (a commented Gemini example is in `.env.example`).

```
python chatbot.py
python discover_categories.py       # one LLM request with all emails -> data/discovered_topics.json
python categorize.py                # writes emails_categorized.csv, prints agreement with the gold set
```

`categorize.py` makes about 274 LLM calls (one per email, more on retries). Free tiers have per-minute and daily limits: set `LLM_REQUEST_DELAY_SECONDS` for the per-minute limit. After 3 "LLM unavailable" errors in a row it stops and does not overwrite `emails_categorized.csv`. `python categorize.py --limit 10` labels only the first 10 emails.

Test result at this commit: `pytest -q` → **111 passed**.

Flow diagrams: `dot -Tpng -Gdpi=150 diagrams/flows.dot -o flow_diagrams.png` (needs Graphviz).

## Project structure

```
chatbot.py               CLI: email in, customer reply or CC-agent message out
categorize.py            labels all emails -> emails_categorized.csv, prints gold-set agreement
discover_categories.py   stage 1: LLM proposes topics -> data/discovered_topics.json
emails_categorized.csv   every email with category, reason, language, order numbers, flags, classifier used
analysis.ipynb           EDA: categories, gold-set agreement, flags, low-hanging fruit, observations
flow_diagrams.png/.pdf   conversation flows (rendered from diagrams/flows.dot)
requirements.txt         dependencies
.env.example             configuration keys, empty values
pytest.ini               pytest settings
data/emails.csv          input dataset (274 emails)
data/discovered_topics.json  raw output of topic discovery
data/gold_labels.csv     40 manually labelled emails
diagrams/flows.dot       Graphviz source of the flow diagrams
src/config.py            settings from environment variables; secrets hidden in repr
src/llm.py               the only module that calls an LLM (OpenAI-compatible), JSON + Pydantic + retry
src/taxonomy.py          the 8 categories, definitions, tie-break rules
src/schemas.py           Pydantic schema of the classifier answer
src/extract.py           text normalization, order-number regex
src/guardrails.py        legal / angry / health flags (regex, no LLM)
src/classifier.py        LLM classifier with keyword-rules fallback
src/orders_api.py        client for the mock cancel endpoint
src/faq.py               loads verified FAQ entries only
src/faq.yaml             FAQ answers with source URL, check date, verified flag
src/responder.py         per-category handlers and all customer-facing templates
tests/conftest.py        fixtures: dataset emails by id
tests/test_extract.py    order-number extraction
tests/test_guardrails.py legal, angry and health flags
tests/test_faq.py        FAQ loading and validation
tests/test_orders_api.py orders API client, observed and documented responses
tests/test_chatbot_rules_mode.py  chatbot end to end without an LLM, real emails
tests/test_injection.py  prompt injection against the cancellation
```

## Design decisions

- **Templates instead of generated text.** Every customer-facing text is a template from `TEMPLATES` in `src/responder.py` or a verified FAQ answer copied verbatim. The LLM only classifies and picks an FAQ id (the schema only allows known ids). It never writes text for the customer, so it cannot invent a policy, a price or a refund.
- **Rules in code, not in the prompt.** The assignment's rules are enforced in Python:
  - legal words (súd, právnik, SOI, ochrana spotrebiteľa, all inflections, with or without diacritics) are checked first; then the bot does not reply and escalates;
  - angry (mostly capitals, `!!`, or anger words) → the reply starts with the calming phrase;
  - health flag → the advisor/doctor sentence; dosing questions are never answered;
  - informal "ty", greeting "Ahoj," and signature "Tím zákazníckej podpory" are in the templates;
  - returns and complaints use the address and "Vratka"/"Reklamácia" + order number from the assignment.
- **Cancel guard.** Cancellation is the only side effect. The orders API is called only when all of these hold:
  1. category is `order_cancellation`;
  2. exactly one order number in the email (0 → ask for it, 2+ → escalate);
  3. no change words (`zmen*`, `uprav*`, `adres*`) → otherwise "cancel or change?" is escalated;
  4. an explicit cancel word (`zruš*`, `storn*`) → the LLM label alone never cancels.

  `tests/test_injection.py` patches the LLM to always answer `order_cancellation`, as if an injection worked. Removing check 4 makes 2 of its tests fail (checked: 2 failed, 109 passed).
- **No automatic retry of the cancel POST.** In a real system cancellation is not idempotent: after a timeout we do not know whether it happened, so the bot escalates.
- **The refund amount comes from the orders API.** The API is the source of truth for the order, so after a successful cancellation the reply says "Vrátime ti 45,99 €." with the API's `refund_amount` in Slovak format. The amount is shown only for `"status": "success"` and a positive number, and not when `previous_status` is `pending_payment` (nothing was paid, so nothing is refunded); otherwise the reply only confirms the cancellation. The mock returns 45.99 for every order; a real API would return the real amount.
- **Escalate when unsure.** Rules that are unsure, LLM errors, an unexpected API status, a repeat complaint ("tretíkrát", "znova"), a question with no verified FAQ answer → an agent message with the reason.
- **Secrets.** Keys only from `.env`. Exceptions from `requests` contain the URL with `?api_key=…`, so they are never forwarded; LLM errors report only the exception class name.

Trade-offs I accepted:

- Templates are safer than generated text, but the replies sound less natural.
- Rules in code are predictable and testable, but they cover fewer phrasings. That is why the LLM is the main classifier and the rules are only the fallback.
- The bot escalates a lot: order status and order modification need APIs that do not exist. This is the honest result of the "only verified facts" rule.

## What is mocked or unverified

- **Orders API** is the assignment's mock: always HTTP 200 via a 302 redirect, the same refund amount 45.99 for every success, 69743 not cancellable despite the assignment. See "Observed behaviour of the orders API".
- **FAQ vs assignment conflict.** The header of `src/faq.yaml` records it (checked 2026-10-30): e-shop describes a different return process (online form, Packeta drop-off or courier pickup, a different address "a different warehouse address"), and the website's FAQ and terms disagree on who pays for returns. **The assignment wins:** entries describing the website's process were not included. 8 FAQ entries are marked `verified: true`; only those are loaded.
- **LLM.** Developed and tested with `gemini-3.5-flash-lite` through Google's OpenAI-compatible endpoint (the model name is saved in `data/discovered_topics.json`). The code has nothing Gemini-specific: any OpenAI-compatible model, including a self-hosted one, works by changing `.env`.
- **Classification quality** is measured only on 40 emails from the same dataset (see section 1).
- **Rules-only mode** was tuned on the same dataset.
- Tests never call the network: the LLM client and `requests` are mocked.

## Next steps

- Sender identity check: cancel only orders that belong to the sender.
- Thread context (`In-Reply-To`), so an answer to "send me the order number" continues the request.
- Read-only APIs (order status, product catalog) as LLM tools; actions (cancel, change) stay behind code guards.
- Circuit breaker for a hanging LLM: switch to rules-only after repeated timeouts instead of waiting on every email.
- A fresh labelled sample to measure accuracy on new emails.
- Confirmation step before cancelling ("reply YES to cancel order X").
- Production version: inbox integration, logging of every decision with its reason, monitoring of the escalation rate.
