# E-mailový bot pre e-shop

Systém roztriedi zákaznícke e-maily do 8 kategórií a `chatbot.py` na každý e-mail vráti buď odpoveď pre zákazníka, alebo systémovú správu pre CC agenta. Zrušenie objednávky volá mock orders API zo zadania.

Výstupy podľa zadania: `emails_categorized.csv`, `analysis.ipynb`, `flow_diagrams.png` / `flow_diagrams.pdf`, `chatbot.py`, tento README, `requirements.txt`.

## Výsledok na 274 e-mailoch

| čo sa stane s e-mailom | e-maily | podiel |
|---|---:|---:|
| **bot vybaví sám**: odpoveď bez poznámky pre agenta (79) + automaticky archivovaný spam (10) | **89** | 32,5 % |
| odpoveď zákazníkovi **a** poznámka pre CC agenta (19 zdravotných otázok, 11 „kolega sa ozve“, 5 chýbajúci tovar, 1 návrat k šablóne) | **36** | 13,1 % |
| iba CC agent | **149** | 54,4 % |

Posledná skupina existuje, lebo bot odpovedá iba z overených faktov: chýba API na stav objednávky (41) a na zmenu objednávky (24), chýba produktový katalóg (36), otázka nemá overenú odpoveď v FAQ (27), ponuky partnerstva a sponzoringu patria človeku (12) a právne slová sa podľa zadania vždy eskalujú (2); zvyšných 7 zastavili kontroly pred zrušením, opakovaná reklamácia alebo vrátenie darčeka.

Čísla pochádzajú z `emails_categorized.csv` a `data/reply_eval.csv`; rovnakú tabuľku počíta `analysis.ipynb` (Zhrnutie).

## Ako bot funguje

E-mail prejde cez `src/extract.py` (čísla objednávok), `src/guardrails.py` (legal, angry, health flagy, regex bez LLM), `src/classifier.py` (kategória a kind) a `src/responder.py` (handler podľa kategórie).

- **Pravidlá zadania sú v kóde, nie v prompte:** právne slová (súd, právnik, SOI, ochrana spotrebiteľa, všetky tvary, s diakritikou aj bez) sa kontrolujú ako prvé a bot neodpovedá; nahnevaný zákazník dostane upokojujúcu vetu; odpoveď je v tykaní; pri zdravotnej otázke bot neradí o dávkovaní a odkáže na výživového poradcu alebo lekára; vrátenie a reklamácia dostanú adresu E-shop, Hlavná 1, 040 01 Košice a „Vratka“ / „Reklamácia“ + číslo objednávky; zrušenie ide cez API.
- Upokojujúca veta nasleduje hneď po pozdrave „Ahoj,“. Je to môj výklad pokynu „začni odpoveď upokojujúcou frázou“.
- Jediné výnimky z pokynov na vrátenie a reklamáciu sú chýbajúci tovar (nie je čo poslať späť) a vrátenie darčeka (darčekové položky sa podľa e-shop nevracajú); oba prípady idú človeku.
- **Kontrola pred zrušením.** Zrušenie je jediný vedľajší účinok. API sa zavolá, iba ak platí všetko: kategória `order_cancellation`, presne jedno číslo označené ako objednávka („obj.“, „objednávka“, „č.“, …), žiadne slová zmeny (`zmen*`, `uprav*`, `adres*`), výslovné slovo zrušenia (`zruš*`, `storn*`) a žiadny zápor pri ňom („nerušte“, „nechcem zrušiť“). Samotný LLM label nikdy objednávku nezruší.
- **Kind od LLM** spresní akciu v rámci kategórie: spam sa archivuje, partnerstvo ide človeku, chýbajúci tovar dostane šablónu „kolega skontroluje zásielku“.
- **Overené FAQ:** `src/faq.yaml`, každý záznam má zdrojovú URL a dátum overenia; načítajú sa iba záznamy s `verified: true` (8).
- **Formulácia LLM je voliteľná.** Kód vyberie akciu a fakty, LLM z nich iba sformuluje telo odpovede, deterministický validator (`src/reply_validator.py`) ho skontroluje a pri zamietnutí sa použije šablóna. Pozdrav, upokojujúcu vetu a podpis „Tím zákazníckej podpory“ pridáva vždy kód. Bot funguje aj bez LLM: `--rules-only` (klasifikácia podľa kľúčových slov, iba šablóny) a `--no-generate` (LLM iba klasifikuje).

Konverzačné toky pre najčastejšie kategórie sú v `flow_diagrams.png` / `.pdf` (zdroj `diagrams/customer_flows.dot`); sivé prerušované uzly sú návrh, ktorý vyžaduje API alebo katalóg. Technický graf s názvami funkcií je `flow_diagrams_technical.png` (`diagrams/flows_technical.dot`).

## Aký prístup som použil na kategorizáciu

Projekt som vyvíjal s pomocou AI asistenta na programovanie; kategórie, návrhové rozhodnutia, overenie FAQ, gold labels a ručná kontrola odpovedí sú moje.

1. **Hľadanie tém pomocou AI.** `discover_categories.py` pošle všetkých 274 e-mailov do LLM v jednej požiadavke a pýta si typy požiadaviek s definíciami, príkladmi id a približnými počtami (`data/discovered_topics.json`). Model navrhol 7 tém a 9 e-mailov nezaradil; všetkých 9 je spam alebo phishing.
2. **Moja revízia.** Témy som prešiel a zafixoval 8 kategórií v `src/taxonomy.py` s jednoriadkovými definíciami a pravidlami pre e-maily s dvoma zámermi. Navrhnutú tému `order_cancellation_modification` som rozdelil (zrušenie má API, zmena nie) a pridal `non_customer` pre spam a ponuky partnerstva.
3. **Klasifikácia.** `categorize.py` označí každý e-mail LLM klasifikátorom (prompt `classify-v2`): e-mail je zabalený v `<email>…</email>`, odpoveď je JSON validovaný Pydantic schémou, pri chybe sa model opýta znova s popisom chyby (najviac 3 pokusy). Bez LLM sa použijú kľúčové slová; keď si nie sú isté, e-mail nedostane kategóriu a ide agentovi.

`emails_categorized.csv` obsahuje `id`, `subject`, `email_text`, `category`, `kind`, `category_reason`, `detected_language`, `order_numbers`, `legal_flag`, `angry_flag`, `health_flag` a `classified_by`.

## Prečo som vytvoril tieto kategórie

Kategórie som zvolil podľa toho, čo bot s e-mailom **urobí**, nielen podľa témy. Každá vedie k jednému handleru:

| category | e-maily | čo bot urobí |
|---|---:|---|
| product_question | 55 | zdravotná otázka → šablóna s odkazom na lekára / výživového poradcu; ostatné → agent (chýba katalóg) |
| order_status | 41 | agent (chýba API na stav objednávky) |
| complaint | 39 | adresa + „Reklamácia“; opakovaná reklamácia → agent; chýbajúci tovar → „kolega sa ozve“ |
| general_faq | 35 | overená odpoveď z FAQ, inak agent |
| return_refund | 34 | adresa + „Vratka“ + prípadne overené FAQ; darček → agent |
| order_cancellation | 24 | orders API po kontrolách; bez čísla si ho bot vypýta |
| order_modification | 24 | agent (chýba API na zmenu objednávky) |
| non_customer | 22 | spam sa archivuje; partnerstvo a sponzoring → agent |

- Zrušenie a zmenu som rozdelil, lebo zrušenie bot vykoná sám a zmenu musí urobiť človek.
- Stav objednávky je samostatná kategória: je to druhá najväčšia skupina a blokuje ju iba chýbajúce API. Keď API bude, zmení sa len jeden handler.
- `kind` určuje LLM iba pre `non_customer` (spam_or_scam 10, sponsorship_or_event 9, partnership 3) a `complaint` (damaged 14, wrong_item 9, expired_or_defective 7, missing_item 5, process_question 4). Spam sa archivuje, iba ak nemá číslo objednávky ani legal flag. Princíp: na eskaláciu stačí jeden zdroj (AI alebo pravidlá), na akciu sú potrebné oba.
- 8 kategórií je v rozsahu 5–8 zo zadania; najmenšia má 22 e-mailov.

## Aké edge cases som identifikoval

| id | e-mail (skrátene) | čo sa stane a prečo |
|---|---|---|
| 96 | „Obj. 81547 ZRUŠIŤ IHNEĎ! Zle som vyplnil adresu!“ | Zrušiť alebo zmeniť? Slovo `adres*` zastaví zrušenie a e-mail ide agentovi. LLM tu v rôznych behoch menil kategóriu, preto o zrušení rozhodujú kontroly v kóde. |
| 4 | dve objednávky 66481 a 66482, „zrušte jednu“ | Dve čísla → agent; bot nikdy nevyberá, ktorú objednávku zruší. |
| 68 | zrušenie objednávky, ktorú urobil kamarát | Bez čísla si ho bot vypýta. Nevie overiť, komu objednávka patrí. |
| 129 | „Objednávka pre právnickú osobu“ | „právnická osoba“ nie je právnik: legal regex hľadá `pravnik*`, nie `pravn*`. |
| 1 | „UŽ TÝŽDEŇ ČAKÁM NA OBJEDNÁVKU 68247!“ | Nahnevaný, ale stav objednávky → iba agent, správa označená `[angry]`. |
| 69 | vrátenie darčekového balíčka | Darčekové položky sa podľa e-shop nevracajú; rozhodne človek. |
| 233 | „Už 4 dni žiadna zmena v stave“ | Pravidlá vidia „zmena“ a povedia `order_modification` (jediný nesprávny rules label na gold sete); LLM správne `order_status`. |
| 21, 208, 268 | „10000 návštevníkov“, „50000 EUR“, „15000 followerov“ | Päťmiestne čísla, ktoré nie sú objednávky; číslo s jednotkou alebo sumou sa preskočí. |
| — | stĺpec `language` | Vždy `sk`, aj pri anglickom a nemeckom spame; LLM rozpoznal iný jazyk pri 7 e-mailoch. Bot odpovedá vždy po slovensky. |

## Výsledky

**Kategorizácia.** Všetkých 274 e-mailov označil LLM, žiadny nezostal bez kategórie. `data/gold_labels.csv` obsahuje 40 náhodne vybraných e-mailov, ktoré som označil ručne skôr, ako existoval výstup modelu.

| | LLM (`classify-v2`) | rules-only |
|---|---:|---:|
| gold: rovnaká kategória ako moja | 40 | 32 |
| gold: iná kategória | 0 | 1 (id 233) |
| gold: bez kategórie (agent) | 0 | 7 |
| všetkých 274: bez kategórie | 0 | 73 (26,6 %) |

LLM: 40/40, 95 % Wilsonov interval 91,2 %–100 %. Vzorka je malá a označil som ju sám, takže výsledok ukazuje, že LLM sa drží taxonómie, nie presnosť na nových e-mailoch. Rules-only som ladil na tom istom datasete; tam, kde rozhodne, sa zhoduje s LLM na 193 z 201 e-mailov a jeho chyby sú väčšinou „bez kategórie“, teda eskalácia.

**Evaluácia odpovedí** (`data/reply_eval.csv`, prompt `reply-gen-v9`, model `gemini-3.5-flash-lite`): 115 odpovedí pre zákazníka.

- 25 šablón zámerne, LLM sa nevolá: 19 zdravotných otázok, 5 chýbajúci tovar, 1 žiadosť o číslo objednávky.
- 90 odpovedí cez LLM: 85 schválil validator na prvý pokus, 4 po druhom pokuse (id 12, 102, 117, 227), 1 sa vrátila k šablóne (id 33). Zákazník dostane 89 vygenerovaných odpovedí a 26 šablón.
- Validator zaznamenal 7 dôvodov zamietnutia pri 5 odpovediach: 4 × chýbajúca povinná časť, 2 × nekryté odmietnutie, 1 × nekrytý sľub („čoskoro“). Priemer pokusov 1,06.

**Ručná kontrola:** 15 odpovedí, 13 v poriadku. Nie v poriadku: id 33 (bezpečná šablóna, ale neodpovedá na otázku o kuriérovi) a id 270 (preklep a zopakované „rozumiem“ po upokojujúcej vete).

`pytest -q` → **368 passed** (bez siete a bez LLM).

## Známe obmedzenia

Keď si bot nie je istý, eskaluje; preto väčšina obmedzení znamená viac práce pre agenta, nie nesprávnu odpoveď zákazníkovi.

- Bot neoveruje identitu odosielateľa: zrušiť objednávku môže ktokoľvek, kto pozná jej číslo.
- Bot je jednokolový: keď si vypýta číslo objednávky, odpoveď zákazníka príde ako nový e-mail bez kontextu.
- Validator kontroluje fakty, povinné časti a zakázané sľuby, nie gramatiku. Niektoré vygenerované odpovede majú drobné chyby (id 31 „objednávki“, id 259 neobratná veta, id 270).
- Zoznamy slov v guardrails a vo validatore nemusia zachytiť každú formuláciu a kmene môžu zablokovať neškodné slová. Health flag sa spustí aj pri alergii na materiál oblečenia (id 253).
- Vrátenie otvorených potravín ide podľa pravidla zadania (adresa + „Vratka“), hoci obchodné podmienky vylučujú otvorený hygienicky zapečatený tovar (id 43, 85, 182, 209).
- Otázka na kontakt je klasifikovaná ako reklamácia (id 198).
- E-maily o stave objednávky bez čísla (2 zo 41) idú rovno agentovi; bot si číslo nevypýta.
- Kvalita klasifikácie je zmeraná iba na 40 e-mailoch z toho istého datasetu; rules-only je ladený na tých istých dátach.
- Orders API je mock zo zadania a správa sa inak, ako opisuje zadanie (Príloha). e-shop opisuje iný proces vrátenia (online formulár, iná adresa); platí zadanie, takže záznamy FAQ s procesom z webu som nezaradil.

## Čo by som zmenil alebo doplnil, keby som mal viac priestoru

- Vypýtať si číslo objednávky aj pri stave objednávky bez čísla a potvrdenie pred zrušením.
- Vrátenie otvorených potravín poslať človeku; kind pre typ produktu pri zdravotných otázkach (doplnok vs. oblečenie).
- LLM signály pre ďalšie eskalácie v kombinácii s kľúčovými slovami.
- Silnejší model na formulovanie odpovedí a kontrolu šablón rodeným hovoriacim.
- Novú označenú vzorku s druhým anotátorom a porovnanie s prístupom embeddings + clustering.
- Circuit breaker pre zaseknutý LLM.

## Čo by systém potreboval, aby chatbot dokázal riešiť požiadavky plnohodnotnejšie

- **Overenie identity zákazníka** pred zrušením (najväčšia medzera).
- **API na stav objednávky a sledovanie zásielky:** 41 e-mailov `order_status` by dostalo odpoveď so stavom; návrh toku je v `flow_diagrams.png` („návrh – vyžaduje API“).
- **API na zmenu objednávky:** 24 e-mailov `order_modification`.
- **Produktový katalóg** s overenými faktami (zloženie, príchuť, veľkosť, sklad): 36 z 55 e-mailov `product_question` bez zdravotného flagu („návrh – vyžaduje katalóg“).
- **Kontext vlákna e-mailov** (`In-Reply-To`), aby doplnené číslo objednávky nadviazalo na pôvodnú žiadosť.
- API iba na čítanie (stav, katalóg) by som dal LLM ako nástroje; akcie by ostali za kontrolami v kóde.

## Ako spustiť

Testované na Pythone 3.14, požiadavka 3.11+.

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows   |  source .venv/bin/activate  # Linux
pip install -r requirements.txt
copy .env.example .env              # Windows   |  cp .env.example .env       # Linux

python chatbot.py                   # interaktívne: vložte e-mail, ukončite prázdnym riadkom, "exit" skončí
python chatbot.py --text "..."      # jeden e-mail
python chatbot.py --rules-only      # bez LLM
python chatbot.py --no-generate     # LLM iba klasifikuje, telá odpovedí sú šablóny
pytest -q                           # bez siete, bez LLM
```

Bez `LLM_BASE_URL` a `LLM_MODEL` beží chatbot v rules-only režime. Zrušenie potrebuje `ORDERS_API_URL` a `ORDERS_API_KEY`, inak sa žiadosť o zrušenie eskaluje. S LLM: `python discover_categories.py`, `python categorize.py`, `python evaluate_replies.py` (prepínače v Prílohe).

Diagramy (Graphviz):

```
dot -Tpng -Gdpi=150 diagrams/customer_flows.dot -o flow_diagrams.png
dot -Tpdf diagrams/customer_flows.dot -o flow_diagrams.pdf
dot -Tpng -Gdpi=150 diagrams/flows_technical.dot -o flow_diagrams_technical.png
```

## Štruktúra projektu

```
chatbot.py, categorize.py, discover_categories.py, evaluate_replies.py   spúšťacie skripty
emails_categorized.csv, analysis.ipynb, flow_diagrams.png/.pdf            výstupy zadania
data/        emails.csv, discovered_topics.json, gold_labels.csv, reply_eval.csv
diagrams/    customer_flows.dot (zákaznícke toky), flows_technical.dot (technický graf)
src/         config, llm (jediné volanie LLM), taxonomy, schemas, extract, guardrails, classifier,
             responder, generator, reply_validator, orders_api, faq + faq.yaml, csv_output
tests/       pytest: extrakcia, guardrails, FAQ, orders API, generovanie, validator, injection,
             skripty a chatbot end to end bez LLM
```

## Príloha

**Pozorované správanie orders API** (živý mock som otestoval 2026-10-30 a 2026-10-31 s rovnakými výsledkami):

- Každá odpoveď je presmerovanie 302 a potom HTTP 200 s JSON telom, aj pri chybách; zdokumentované kódy 400/404/401 neprichádzajú. Pravdepodobná príčina: Google Apps Script nevie nastaviť status kód. `src/orders_api.py` preto rozhoduje podľa JSON tela (`status`, `error_code`) a zdokumentované kódy má stále namapované a otestované.
- Odpovede sú stabilné pre dané číslo; `cancelled_at` je čas volania. Výsledok dostanú aj čísla mimo zadania (45726 → success, 66481 a 53268 → `received`, 12345 → not found).
- 69743 vracia `ORDER_NOT_CANCELLABLE` s `pending_payment`, hoci zadanie ju uvádza ako zrušiteľnú; bot to berie ako neočakávaný stav a eskaluje.
- Každý úspech má `refund_amount` 45.99; odpoveď uvádza sumu z API, okrem `pending_payment` (nič nebolo zaplatené). Timeout, 5xx alebo neočakávané telo → agent; POST na zrušenie sa automaticky neopakuje.

**História ladenia promptu na formulovanie odpovedí:**

| prompt | vygenerované | návrat k šablóne | dôvody zamietnutia | priemer pokusov |
|---|---:|---:|---:|---:|
| v4 | 102 zo 109 | 7 | 43 (z toho 33 časových sľubov) | 1,30 |
| v5 | 109 zo 109 | 0 | 4 | 1,03 |
| v9 (zdravie iba šablóna) | 90 z 90 | 0 | 5 | 1,04 |
| v9 + pravidlo pre odmietnutia (aktuálne) | 89 z 90 | 1 | 7 | 1,06 |

v5 a v9 sú prepočítané z verzií `data/reply_eval.csv` v commitoch `e0fda87` a `28b6abe`; v4 nebol commitnutý, čísla som zapísal z výstupu skriptu. Rozdiel v4 → v5 spôsobil zákaz časových sľubov. Zdravotné odpovede som vo v9 nechal iba ako šablónu, lebo každá úprava promptu (v6–v8) priniesla nové zlyhanie. Po v9 som pridal pravidlo pre nekryté odmietnutia: id 33 („nevieme pomôcť“) ho porušilo v oboch pokusoch, preto teraz dostane šablónu. Gold set vznikol v commite `b262f9d` pred prvým behom modelu v `7fc2df0`.

**Počet volaní LLM na e-mail:** právne slová 0; eskalácia, zdravotná odpoveď, chýbajúci tovar 1 (klasifikácia); vrátenie, reklamácia, zrušenie 2 (+ formulácia); FAQ 3 (+ výber FAQ). Zamietnuté telo pridá jedno volanie.

**Poskytovateľ.** Vyvíjal som na bezplatnej úrovni Google Gemini API (`gemini-3.5-flash-lite`, limity v AI Studio 2026-10-30: 15 požiadaviek za minútu, 500 za deň), preto existuje `LLM_REQUEST_DELAY_SECONDS` a skripty sa zastavia po 3 chybách `llm_unavailable` za sebou bez prepísania výstupu. Finálne behy bežali na platenej úrovni. Kód neobsahuje nič špecifické pre Gemini; funguje akýkoľvek OpenAI-kompatibilný endpoint. `LLM_GENERATION_MODEL` môže nasmerovať formulovanie na iný model.

**Prepínače `evaluate_replies.py`:**

```
python evaluate_replies.py                 # úplný beh -> data/reply_eval.new.csv, ak data/reply_eval.csv existuje
python evaluate_replies.py --overwrite     # úplný beh smie prepísať data/reply_eval.csv
python evaluate_replies.py --limit 10      # iba 10 odpovedí -> data/reply_eval.limit.csv
python evaluate_replies.py --revalidate    # bez LLM: aktuálny validator nad uloženými telami
python evaluate_replies.py --ids 33,31     # znova vygeneruje iba tieto riadky, ručná kontrola ostane
```
