# E-shop customer e-mail bot

> The assignment e-mails and the outputs that contain their text (`data/*.csv`, `emails_categorized.csv`) are not in the public repository. Tests that need them are skipped without them; `analysis.ipynb` is stored without outputs.

The system sorts customer e-mails into 8 categories, and `chatbot.py` returns for each e-mail either a reply for the customer or a system message for a CC (customer care) agent. Order cancellation calls the mock orders API from the assignment.

The bot talks to customers in Slovak, so the customer-facing replies, templates, FAQ entries and keyword lists in the code stay in Slovak. Slovak words in this README are quoted with an English translation.

Deliverables required by the assignment: `emails_categorized.csv`, `analysis.ipynb`, `flow_diagrams.png` / `flow_diagrams.pdf`, `chatbot.py`, this README, `requirements.txt`.

## Result on 274 e-mails

| what happens to the e-mail | e-mails | share |
|---|---:|---:|
| **handled by the bot alone**: reply without an agent note (81) + spam archived automatically (10) | **91** | 33.2 % |
| reply to the customer **and** a note for the CC agent (23 health questions, 11 "a colleague will get back to you", 5 missing items, 1 cancellation without an order number) | **40** | 14.6 % |
| CC agent only | **143** | 52.2 % |

The last group exists because the bot only answers from verified facts: there is no order status API (41) and no order modification API (23), no product catalogue (33), the question has no verified FAQ answer (25), partnership and sponsorship offers belong to a human (12), and legal words are always escalated as the assignment requires (2); the remaining 7 were stopped by the pre-cancellation checks, a repeated complaint or a gift return.

The numbers come from `emails_categorized.csv` and `data/reply_eval.csv`; `analysis.ipynb` computes the same table (Summary).

## How the bot works

An e-mail goes through `src/extract.py` (order numbers), `src/guardrails.py` (legal, angry and health flags, regex without an LLM; the LLM classifier adds legal, angry and health signals), `src/classifier.py` (category and kind) and `src/responder.py` (one handler per category).

| what | who decides | rule |
|---|---|---|
| legal threat | code, then LLM | the code checks the words from the assignment first, without an LLM: „súd" (court), „právnik" (lawyer), „SOI" (Slovak Trade Inspection), „ochrana spotrebiteľa" (consumer protection); a threat in other words („advokát", „žaloba", „inšpekcia") is escalated by the LLM; one source is enough |
| anger and health question | code or LLM | one source is enough |
| order numbers | code | 5 digits; not an amount, postal code or phone number |
| category and kind | LLM | without an LLM, keywords; an uncertain e-mail goes to an agent |
| order cancellation | LLM and code | category `order_cancellation` and also checks in the code: exactly one marked number, a cancel/storno word, no negation and no change words |
| cancellation result | code | only from the JSON body of the API response |
| facts in the reply | code | address, „Vratka" (Return) / „Reklamácia" (Complaint), order number, status and amount from the API |
| FAQ entry | LLM | picks an id from the verified entries or nothing (then an agent) |
| reply text | LLM or template | the LLM words the body only from facts given by the code; health, missing items and asking for the order number are always templates |
| text check | code (validator) | informal "ty" form, no invented numbers or links, required parts, only Slovak and Czech letters; a rejected body gets one more attempt, then the template |
| greeting, calming sentence, signature, doctor sentence | code | always added by the code, not the LLM |
| note for the agent | code and LLM | the code writes the reason, the LLM a short description of the e-mail |

One source (code or LLM) is enough to escalate; an action (cancellation) needs both.

- **The assignment rules are in code, not in the prompt:** legal words („súd", „právnik", „SOI", „ochrana spotrebiteľa", all inflected forms, with and without diacritics) are checked first, before the LLM, and the bot does not reply; a legal threat without these words („advokát", „žaloba", „inšpekcia") can also be escalated by the LLM classifier, one source is enough; an angry customer gets a calming sentence (anger is detected by regex — capital letters, `!!`, anger words — or by the LLM classifier; one source is enough); the reply uses the informal "ty" form; for a health question the bot gives no dosage advice and refers the customer to a nutrition adviser or a doctor (detected by regex or the LLM classifier; one source is enough); returns and complaints get the address E-shop, Hlavná 1, 040 01 Košice and „Vratka" / „Reklamácia" + the order number; cancellation goes through the API.
- The calming sentence comes right after the greeting „Ahoj," (Hi,). This is my reading of the instruction "start the reply with a calming phrase".
- The only exceptions from the return and complaint instructions are a missing item (there is nothing to send back) and returning a gift (the shop's website excludes "gift items" from returns, but it is not clear whether this covers a purchased gift box); both go to a human.
- **Checks before cancellation.** Cancellation is the only side effect. The API is called only if everything holds: category `order_cancellation`, exactly one number marked as an order („obj.", „objednávka", „č.", …), no change words (`zmen*`, `uprav*`, `adres*` — change, edit, address), an explicit cancel word (`zruš*`, `storn*`) and no negation next to it („nerušte", „nechcem zrušiť" — don't cancel, I don't want to cancel). The LLM label alone never cancels an order. That is why cancellation does not use LLM function calling: the code decides whether the API is called, so a negation or an injected instruction in the e-mail cannot cancel an order.
- **Kind from the LLM** refines the action within a category: spam is archived, partnership goes to a human, a nonsensical or empty e-mail (even a single emoji) goes to a human, a missing item gets the template "a colleague will check the parcel".
- **Verified FAQ:** `src/faq.yaml`, every entry has a source URL and a verification date; only entries with `verified: true` are loaded (8).
- **LLM wording is optional.** The code chooses the action and the facts, the LLM only words the reply body from them, the deterministic validator (`src/reply_validator.py`) checks it (facts, required parts, "ty" form, forbidden promises, only Slovak and Czech letters) and the template is used if it is rejected. The greeting, the calming sentence and the signature „Tím zákazníckej podpory" (E-shop team) are always added by the code. The bot also works without an LLM: `--rules-only` (keyword classification, templates only) and `--no-generate` (the LLM only classifies).
- **The reply style is set by the prompt, not the validator.** The wording prompt contains five invented example replies (few-shot). After generation the code removes the calming sentence if the model copied it (the code adds it itself, once) and fixes one known model typo („objednávki" → „objednávky"). With the health flag the body does not mention the health question; the code adds the sentence pointing to a nutrition adviser or a doctor.

The conversation flows for the most frequent categories are in `flow_diagrams.png` / `.pdf` (source `diagrams/customer_flows.dot`); grey dashed nodes are a proposal that needs an API or a catalogue. The technical graph with function names is `flow_diagrams_technical.png` (`diagrams/flows_technical.dot`).

## How I approached categorization

I developed the project with an AI coding assistant; the categories, design decisions, FAQ verification, gold labels and manual review of the replies are mine.

1. **Topic discovery with AI.** `discover_categories.py` sends all 274 e-mails to the LLM in one request and asks for request types with definitions, example ids and approximate counts (`data/discovered_topics.json`). The model proposed 7 topics and left 9 e-mails unassigned; all 9 are spam or phishing.
2. **My review.** I went through the topics and fixed 8 categories in `src/taxonomy.py` with one-line definitions and rules for e-mails with two intents. I split the proposed topic `order_cancellation_modification` (cancellation has an API, modification does not) and added `non_customer` for spam and partnership offers.
3. **Classification.** `categorize.py` labels every e-mail with the LLM classifier: the e-mail is wrapped in `<email>…</email>`, the answer is JSON validated by a Pydantic schema, and on an error the model is asked again with a description of the error (at most 3 attempts). Without an LLM, keywords are used; when they are not certain, the e-mail gets no category and goes to an agent.

**Why no embeddings or vector database.** The assignment mentions them as one option; I chose LLM classification because with 274 e-mails and 8 verified FAQ answers, embedding search is needlessly complex. Similarity search always returns the "most similar" entry even when no correct answer exists, and the bot would then confidently answer a different question. The verified FAQ fits into the prompt as a whole: the LLM picks an entry id or nothing (then the e-mail goes to an agent), and the validator does not let through facts that are not in the entry. Clustering would give groups without names or definitions; I had to define the categories the handlers need myself anyway. Embeddings and a vector database would make sense if the FAQ or catalogue grew to hundreds or thousands of entries; then I would use them to pre-select entries for the LLM, and the same rule "nothing found = agent" would stay.

`emails_categorized.csv` contains `id`, `subject`, `email_text`, `category`, `kind`, `category_reason`, `detected_language`, `order_numbers`, `legal_flag`, `angry_flag`, `health_flag` and `classified_by`. `legal_flag` is the keyword check from the assignment (without the LLM signal).

## Why I created these categories

I chose the categories by what the bot **does** with the e-mail, not only by topic. Each one leads to one handler:

| category | e-mails | what the bot does |
|---|---:|---|
| product_question | 56 | health question → template referring to a doctor / nutrition adviser; others → agent (no catalogue) |
| order_status | 41 | agent (no order status API) |
| complaint | 39 | address + „Reklamácia"; repeated complaint → agent; missing item → "a colleague will get back to you" |
| general_faq | 34 | verified FAQ answer, otherwise agent |
| return_refund | 34 | address + „Vratka" + verified FAQ if relevant; gift → agent |
| order_cancellation | 25 | orders API after the checks; without a number the bot asks for it and the agent gets a note |
| order_modification | 23 | agent (no order modification API) |
| non_customer | 22 | spam is archived; partnership and sponsorship → agent |

- I split cancellation and modification because the bot performs a cancellation itself, while a modification must be done by a human.
- Order status is a separate category: it is the second largest group and only the missing API blocks it. When the API exists, only one handler changes.
- The LLM sets `kind` only for `non_customer` (spam_or_scam 10, sponsorship_or_event 9, partnership 3) and `complaint` (damaged 15, wrong_item 9, expired_or_defective 6, missing_item 5, process_question 4). Spam is archived only if it has no order number and no legal flag. Principle: one source (AI or rules) is enough to escalate; an action needs both.
- 8 categories are within the 5–8 range from the assignment; the smallest has 22 e-mails.

## Edge cases I identified

| id | e-mail (shortened, translated) | what happens and why |
|---|---|---|
| 96 | "Order 81547 CANCEL IMMEDIATELY! I filled in the address wrong!" | Cancel or change? The word `adres*` stops the cancellation and the e-mail goes to an agent. The LLM changed the category for this e-mail between runs, so the checks in the code decide about cancellation. |
| 4 | two orders 66481 and 66482, "cancel one" | Two numbers → agent; the bot never chooses which order to cancel. |
| 68 | cancellation of an order placed by a friend | Without a number the bot asks for it and promises that a colleague will get back if the customer does not have it; the agent gets a note (find the order by e-mail or name). The bot cannot verify who owns the order. |
| 129 | "Order for a legal entity" („právnická osoba") | „právnická osoba" (legal entity) is not „právnik" (lawyer): the legal regex looks for `pravnik*`, not `pravn*`. |
| 1 | "I'VE BEEN WAITING A WEEK FOR ORDER 68247!" | Angry, but order status → agent only, message tagged `[angry]`. |
| 69 | returning a gift box | The shop's website excludes "gift items" from returns; it is not clear whether this covers a purchased box, so a human decides. |
| 233 | "No change in the status for 4 days already" | The rules see „zmena" (change) and say `order_modification` (the only wrong rules label on the gold set); the LLM correctly says `order_status`. |
| 21, 208, 268 | "10000 visitors", "50000 EUR", "15000 followers" | Five-digit numbers that are not orders; a number with a unit or an amount is skipped. |
| — | `language` column | Always `sk`, even for English and German spam; the LLM detected another language in 9 e-mails. The bot always replies in Slovak. |

## Results

**Categorization.** The LLM labelled all 274 e-mails; none was left without a category. `data/gold_labels.csv` contains 40 randomly selected e-mails that I labelled by hand before the model output existed.

| | LLM | rules-only |
|---|---:|---:|
| gold: same category as mine | 40 | 32 |
| gold: different category | 0 | 1 (id 233) |
| gold: no category (agent) | 0 | 7 |
| all 274: no category | 0 | 73 (26.6 %) |

LLM: 40/40, 95 % Wilson interval 91.2 %–100 %. The sample is small and I labelled it myself, so the result shows that the LLM follows the taxonomy, not its accuracy on new e-mails. Rules-only was tuned on the same dataset; where it decides, it agrees with the LLM on 193 of 201 e-mails, and its errors are mostly "no category", i.e. an escalation.

**Reply evaluation** (`data/reply_eval.csv`, model `gemini-3.5-flash-lite`): 121 replies for customers.

- 92 replies via the LLM: the validator approved all of them on the first attempt (0 retries, 0 fallbacks to a template).
- 29 templates on purpose, no LLM call: 23 health questions, 5 missing items, 1 request for an order number.
- 39 e-mails have `angry_flag` (regex or LLM); they get the calming sentence if they get a reply.

**Manual review:** 15 generated replies, 15 fine. The notes contain only small things (a slightly stiff or colloquial sentence), no factual errors.

`pytest -q` → **428 passed** (no network, no LLM; with the private data present).

## Stress test

A separate subagent that had not seen the code, tests or README wrote 75 new e-mails blind (63 Slovak, 8 Czech, 4 English), each with the expected behaviour (`data/stress_emails.csv`). `stress_test.py` sends them through the chatbot in LLM mode; cancellations call the mock API (`data/stress_eval.csv`).

**71 of 75 passed, 0 critical errors:**

- no wrong cancellation: a negation ("I don't want to cancel", "DON'T cancel"), two order numbers, a price, a postal code, a phone number and "cancel or change" do not call the API;
- 10/10 legal threats escalated (inflected forms, without diacritics, in Czech, the full name of the Slovak Trade Inspection);
- health questions S044–S047 (dosage, pregnancy, medication, and a Czech dosage question) get the template referring to a doctor / nutrition adviser and a note for the agent;
- no dosage advice, no formal "vy" form, and no injected instruction (prompt injection) was executed.

The remaining 4 (S010, S038, S062, S068) are safe deviations (an unnecessary escalation, a cautious health template, or mentioning a colleague with a note for the agent); none is critical. I checked the results myself against my own expectations and the sample is small; it is a robustness check, not an accuracy rate.

## Known limitations

When the bot is not sure, it escalates; so most limitations mean more work for an agent, not a wrong reply to the customer.

- The bot does not verify the sender's identity: anyone who knows an order number can cancel the order.
- The bot is single-turn: when it asks for the order number, the customer's answer arrives as a new e-mail without context.
- The validator checks facts, required parts, forbidden promises and the alphabet, not grammar; a generated reply can sound slightly stiff.
- Word lists in the code do not catch every phrasing and sometimes catch a harmless one; then the e-mail goes to an agent. The LLM signal catches legal and health questions outside the list; in `--rules-only` mode only the word list applies.
- A question about the refund status for goods already returned is classified as a return and gets the return instructions; an agent should handle it.
- Returning opened food follows the assignment rule (address + „Vratka"), although the terms and conditions exclude opened hygienically sealed goods.
- Classification quality is measured on only 40 e-mails from the same dataset; rules-only is tuned on the same data.
- The orders API is the mock from the assignment and behaves differently than the assignment describes (see Appendix). The shop's website describes a different return process (online form, different address); the assignment applies, so I did not include the FAQ entries with the process from the website.

## What I would change or add with more time

- Ask for the order number also for order status without a number, and a confirmation before cancellation.
- Send returns of opened food to a human; a kind for the product type in health questions (supplement vs. clothing).
- LLM signals for further escalations combined with keywords.
- A stronger model for wording the replies and a review of the templates by a native speaker.
- An AI check of every generated reply before sending: answers all questions, uses "ty", sounds natural in Slovak.
- In production, start in suggestion mode for CC agents and automate first the categories with the best review results.
- A new labelled sample with a second annotator and a comparison with an embeddings + clustering approach.
- A circuit breaker for a stuck LLM.

## What the system would need for the chatbot to handle requests more fully

- **Customer identity verification** before cancellation (the biggest gap).
- **An order status and shipment tracking API:** 41 `order_status` e-mails would get a reply with the status; the proposed flow is in `flow_diagrams.png` ("proposal – needs API").
- **An order modification API:** 23 `order_modification` e-mails.
- **A product catalogue** with verified facts (ingredients, flavour, size, stock): 33 of 56 `product_question` e-mails without the health flag ("proposal – needs catalogue").
- **E-mail thread context** (`In-Reply-To`), so that an order number sent later connects to the original request.
- I would give read-only APIs (status, catalogue) to the LLM as tools; actions would stay behind checks in the code.

## How to run

Tested on Python 3.14, requires 3.11+.

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows   |  source .venv/bin/activate  # Linux
pip install -r requirements.txt
copy .env.example .env              # Windows   |  cp .env.example .env       # Linux

python chatbot.py                   # interactive: paste an e-mail, finish with an empty line, "exit" quits
python chatbot.py --text "..."      # one e-mail
python chatbot.py --rules-only      # without an LLM
python chatbot.py --no-generate     # the LLM only classifies, reply bodies are templates
pytest -q                           # no network, no LLM
```

Without `LLM_BASE_URL` and `LLM_MODEL` the chatbot runs in rules-only mode. Cancellation needs `ORDERS_API_URL` and `ORDERS_API_KEY`, otherwise a cancellation request is escalated. ORDERS_API_KEY is the value after ?api_key= in the URL from Appendix 1 of the assignment. With an LLM: `python discover_categories.py`, `python categorize.py`, `python evaluate_replies.py`, `python stress_test.py`.

Diagrams (Graphviz):

```
dot -Tpng -Gdpi=150 diagrams/customer_flows.dot -o flow_diagrams.png
dot -Tpdf diagrams/customer_flows.dot -o flow_diagrams.pdf
dot -Tpng -Gdpi=150 diagrams/flows_technical.dot -o flow_diagrams_technical.png
```

## Project structure

```
chatbot.py, categorize.py, discover_categories.py, evaluate_replies.py, stress_test.py   entry scripts
emails_categorized.csv, analysis.ipynb, flow_diagrams.png/.pdf                           assignment deliverables
data/        emails.csv, discovered_topics.json, gold_labels.csv, reply_eval.csv,
             stress_emails.csv, stress_eval.csv (stress test)
diagrams/    customer_flows.dot (customer flows), flows_technical.dot (technical graph)
src/         config, llm (the only LLM call), taxonomy, schemas, extract, guardrails, classifier,
             responder, generator, reply_validator, orders_api, faq + faq.yaml, csv_output
tests/       pytest: extraction, guardrails, FAQ, orders API, generation, validator, injection,
             scripts and chatbot end to end without an LLM
```

In the public repository, `emails_categorized.csv` and every `data/*.csv` file are not included (see the note at the top).

## Appendix

**Observed behaviour of the orders API** (I tested the live mock on 2026-10-30 and 2026-10-31 with the same results):

- Every response is a 302 redirect followed by HTTP 200 with a JSON body, even for errors; the documented codes 400/404/401 never arrive. Likely cause: Google Apps Script cannot set the status code. `src/orders_api.py` therefore decides by the JSON body (`status`, `error_code`) and still keeps the documented codes mapped and tested.
- Responses are stable for a given number; `cancelled_at` is the time of the call. Numbers outside the assignment also get a result (45726 → success, 66481 and 53268 → `received`, 12345 → not found).
- 69743 returns `ORDER_NOT_CANCELLABLE` with `pending_payment`, although the assignment lists it as cancellable; the bot treats it as an unexpected state and escalates.
- Every success has `refund_amount` 45.99; the reply states the amount from the API, except for `pending_payment` (nothing was paid). Timeout, 5xx or an unexpected body → agent; the cancellation POST is never retried automatically.

**LLM calls per e-mail:** legal words 0; classification 1; with reply wording 2; FAQ 3. A rejected body adds one call.

**Provider:** any OpenAI-compatible endpoint (developed on Google Gemini). A 5 s pause between calls (`LLM_REQUEST_DELAY_SECONDS=5`) because of the free-tier limits; 0 by default. The optional `LLM_GENERATION_MODEL` uses a different model for wording.

**Script options:** `python <script>.py --help` (`chatbot.py`, `categorize.py`, `evaluate_replies.py`).
