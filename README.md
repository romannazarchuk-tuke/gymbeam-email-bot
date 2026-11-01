# E-mailový bot pre e-shop

Systém roztriedi zákaznícke e-maily do 8 kategórií a `chatbot.py` na každý e-mail vráti buď odpoveď pre zákazníka, alebo systémovú správu pre CC agenta. Zrušenie objednávky volá mock orders API zo zadania.

Výstupy podľa zadania: `emails_categorized.csv`, `analysis.ipynb`, `flow_diagrams.png` / `flow_diagrams.pdf`, `chatbot.py`, tento README, `requirements.txt`.

## Výsledok na 274 e-mailoch

| čo sa stane s e-mailom | e-maily | podiel |
|---|---:|---:|
| **bot vybaví sám**: odpoveď bez poznámky pre agenta (81) + automaticky archivovaný spam (10) | **91** | 33,2 % |
| odpoveď zákazníkovi **a** poznámka pre CC agenta (23 zdravotných otázok, 11 „kolega sa ozve“, 5 chýbajúci tovar, 1 zrušenie bez čísla objednávky) | **40** | 14,6 % |
| iba CC agent | **143** | 52,2 % |

Posledná skupina existuje, lebo bot odpovedá iba z overených faktov: chýba API na stav objednávky (41) a na zmenu objednávky (23), chýba produktový katalóg (33), otázka nemá overenú odpoveď v FAQ (25), ponuky partnerstva a sponzoringu patria človeku (12) a právne slová sa podľa zadania vždy eskalujú (2); zvyšných 7 zastavili kontroly pred zrušením, opakovaná reklamácia alebo vrátenie darčeka.

Čísla pochádzajú z `emails_categorized.csv` a `data/reply_eval.csv`; rovnakú tabuľku počíta `analysis.ipynb` (Zhrnutie).

## Ako bot funguje

E-mail prejde cez `src/extract.py` (čísla objednávok), `src/guardrails.py` (legal, angry, health flagy, regex bez LLM; legal, angry a health doplní LLM klasifikátor), `src/classifier.py` (kategória a kind) a `src/responder.py` (handler podľa kategórie).

| čo | kto rozhoduje | pravidlo |
|---|---|---|
| právna hrozba | kód, potom LLM | slová zo zadania (súd, právnik, SOI, ochrana spotrebiteľa) kontroluje kód ako prvé, bez LLM; hrozbu inými slovami (advokát, žaloba, inšpekcia) eskaluje LLM; stačí jeden zdroj |
| hnev a zdravotná otázka | kód alebo LLM | stačí jeden zdroj |
| čísla objednávok | kód | 5 číslic; nie suma, PSČ ani telefón |
| kategória a kind | LLM | bez LLM kľúčové slová; neistý e-mail ide agentovi |
| zrušenie objednávky | LLM a kód | kategória `order_cancellation` a zároveň kontroly v kóde: jedno označené číslo, slovo zruš/storno, bez záporu a bez slov zmeny |
| výsledok zrušenia | kód | iba podľa JSON tela odpovede API |
| fakty v odpovedi | kód | adresa, „Vratka“ / „Reklamácia“, číslo objednávky, stav a suma z API |
| záznam FAQ | LLM | vyberie id z overených záznamov alebo nič (vtedy agent) |
| text odpovede | LLM alebo šablóna | LLM sformuluje telo iba z faktov od kódu; zdravie, chýbajúci tovar a žiadosť o číslo sú vždy šablóna |
| kontrola textu | kód (validator) | tykanie, žiadne vymyslené čísla a odkazy, povinné časti, iba slovenská a česká abeceda; zamietnuté telo dostane jeden nový pokus, potom šablóna |
| pozdrav, upokojujúca veta, podpis, veta o lekárovi | kód | pridá vždy kód, nie LLM |
| poznámka pre agenta | kód a LLM | dôvod napíše kód, krátky popis e-mailu LLM |

Na eskaláciu stačí jeden zdroj (kód alebo LLM), na akciu (zrušenie) sú potrebné oba.

- **Pravidlá zadania sú v kóde, nie v prompte:** právne slová (súd, právnik, SOI, ochrana spotrebiteľa, všetky tvary, s diakritikou aj bez) sa kontrolujú ako prvé, ešte pred LLM, a bot neodpovedá; právnu hrozbu bez týchto slov (advokát, žaloba, inšpekcia) môže eskalovať aj LLM klasifikátor, stačí jeden zdroj; nahnevaný zákazník dostane upokojujúcu vetu (hnev rozpozná regex — veľké písmená, `!!`, slová hnevu — alebo LLM klasifikátor; stačí jeden zdroj); odpoveď je v tykaní; pri zdravotnej otázke bot neradí o dávkovaní a odkáže na výživového poradcu alebo lekára (zdravotnú otázku rozpozná regex alebo LLM klasifikátor; stačí jeden zdroj); vrátenie a reklamácia dostanú adresu E-shop, Hlavná 1, 040 01 Košice a „Vratka“ / „Reklamácia“ + číslo objednávky; zrušenie ide cez API.
- Upokojujúca veta nasleduje hneď po pozdrave „Ahoj,“. Je to môj výklad pokynu „začni odpoveď upokojujúcou frázou“.
- Jediné výnimky z pokynov na vrátenie a reklamáciu sú chýbajúci tovar (nie je čo poslať späť) a vrátenie darčeka (e-shop vylučuje z vrátenia „darčekové položky“, ale nie je jasné, či sa to týka kúpeného darčekového balíčka); oba prípady idú človeku.
- **Kontrola pred zrušením.** Zrušenie je jediný vedľajší účinok. API sa zavolá, iba ak platí všetko: kategória `order_cancellation`, presne jedno číslo označené ako objednávka („obj.“, „objednávka“, „č.“, …), žiadne slová zmeny (`zmen*`, `uprav*`, `adres*`), výslovné slovo zrušenia (`zruš*`, `storn*`) a žiadny zápor pri ňom („nerušte“, „nechcem zrušiť“). Samotný LLM label nikdy objednávku nezruší. Preto zrušenie nevolá LLM cez function calling: o volaní API rozhoduje kód, takže zápor alebo vložená inštrukcia v e-maile nemôže objednávku zrušiť.
- **Kind od LLM** spresní akciu v rámci kategórie: spam sa archivuje, partnerstvo ide človeku, nezmyselný alebo prázdny e-mail (aj samotný emoji) ide človeku, chýbajúci tovar dostane šablónu „kolega skontroluje zásielku“.
- **Overené FAQ:** `src/faq.yaml`, každý záznam má zdrojovú URL a dátum overenia; načítajú sa iba záznamy s `verified: true` (8).
- **Formulácia LLM je voliteľná.** Kód vyberie akciu a fakty, LLM z nich iba sformuluje telo odpovede, deterministický validator (`src/reply_validator.py`) ho skontroluje (fakty, povinné časti, tykanie, zakázané sľuby, iba slovenská a česká abeceda) a pri zamietnutí sa použije šablóna. Pozdrav, upokojujúcu vetu a podpis „Tím zákazníckej podpory“ pridáva vždy kód. Bot funguje aj bez LLM: `--rules-only` (klasifikácia podľa kľúčových slov, iba šablóny) a `--no-generate` (LLM iba klasifikuje).
- **Štýl odpovedí určuje prompt, nie validator.** Prompt na formulovanie obsahuje päť vymyslených vzorových odpovedí (few-shot). Po vygenerovaní kód odstráni upokojujúcu vetu, ak ju model skopíroval (kód ju pridáva sám, raz), a opraví jeden známy preklep modelu („objednávki“ → „objednávky“). Pri zdravotnom flagu telo otázku o zdraví nespomína; vetu s odkazom na výživového poradcu alebo lekára pridá kód.

Konverzačné toky pre najčastejšie kategórie sú v `flow_diagrams.png` / `.pdf` (zdroj `diagrams/customer_flows.dot`); sivé prerušované uzly sú návrh, ktorý vyžaduje API alebo katalóg. Technický graf s názvami funkcií je `flow_diagrams_technical.png` (`diagrams/flows_technical.dot`).

## Aký prístup som použil na kategorizáciu

Projekt som vyvíjal s pomocou AI asistenta na programovanie; kategórie, návrhové rozhodnutia, overenie FAQ, gold labels a ručná kontrola odpovedí sú moje.

1. **Hľadanie tém pomocou AI.** `discover_categories.py` pošle všetkých 274 e-mailov do LLM v jednej požiadavke a pýta si typy požiadaviek s definíciami, príkladmi id a približnými počtami (`data/discovered_topics.json`). Model navrhol 7 tém a 9 e-mailov nezaradil; všetkých 9 je spam alebo phishing.
2. **Moja revízia.** Témy som prešiel a zafixoval 8 kategórií v `src/taxonomy.py` s jednoriadkovými definíciami a pravidlami pre e-maily s dvoma zámermi. Navrhnutú tému `order_cancellation_modification` som rozdelil (zrušenie má API, zmena nie) a pridal `non_customer` pre spam a ponuky partnerstva.
3. **Klasifikácia.** `categorize.py` označí každý e-mail LLM klasifikátorom: e-mail je zabalený v `<email>…</email>`, odpoveď je JSON validovaný Pydantic schémou, pri chybe sa model opýta znova s popisom chyby (najviac 3 pokusy). Bez LLM sa použijú kľúčové slová; keď si nie sú isté, e-mail nedostane kategóriu a ide agentovi.

**Prečo bez embeddingov a vektorovej databázy.** Zadanie ich spomína ako jednu z možností, ja som zvolil klasifikáciu pomocou LLM, lebo pri 274 e-mailoch a 8 overených FAQ odpovediach je embedding vyhľadávanie zbytočne zložité. Vyhľadávanie podľa podobnosti vždy vráti „najpodobnejší" záznam, aj keď správna odpoveď neexistuje, a bot by potom s istotou odpovedal na inú otázku. Overené FAQ sa celé zmestí do promptu: LLM vyberie id záznamu alebo nič (vtedy e-mail ide agentovi) a validator nepustí fakty, ktoré v zázname nie sú. Clustering by dal skupiny bez názvov a definícií; kategórie, ktoré potrebujem pre handlery, som aj tak musel určiť sám. Embeddingy a vektorová databáza by dávali zmysel, keby FAQ alebo katalóg narástli na stovky a tisíce záznamov; vtedy by som ich použil na predvýber záznamov pre LLM a rovnaké pravidlo „nič nenájdené = agent" by ostalo.

`emails_categorized.csv` obsahuje `id`, `subject`, `email_text`, `category`, `kind`, `category_reason`, `detected_language`, `order_numbers`, `legal_flag`, `angry_flag`, `health_flag` a `classified_by`. `legal_flag` je kontrola kľúčových slov zo zadania (bez LLM signálu).

## Prečo som vytvoril tieto kategórie

Kategórie som zvolil podľa toho, čo bot s e-mailom **urobí**, nielen podľa témy. Každá vedie k jednému handleru:

| category | e-maily | čo bot urobí |
|---|---:|---|
| product_question | 56 | zdravotná otázka → šablóna s odkazom na lekára / výživového poradcu; ostatné → agent (chýba katalóg) |
| order_status | 41 | agent (chýba API na stav objednávky) |
| complaint | 39 | adresa + „Reklamácia“; opakovaná reklamácia → agent; chýbajúci tovar → „kolega sa ozve“ |
| general_faq | 34 | overená odpoveď z FAQ, inak agent |
| return_refund | 34 | adresa + „Vratka“ + prípadne overené FAQ; darček → agent |
| order_cancellation | 25 | orders API po kontrolách; bez čísla si ho bot vypýta a agent dostane poznámku |
| order_modification | 23 | agent (chýba API na zmenu objednávky) |
| non_customer | 22 | spam sa archivuje; partnerstvo a sponzoring → agent |

- Zrušenie a zmenu som rozdelil, lebo zrušenie bot vykoná sám a zmenu musí urobiť človek.
- Stav objednávky je samostatná kategória: je to druhá najväčšia skupina a blokuje ju iba chýbajúce API. Keď API bude, zmení sa len jeden handler.
- `kind` určuje LLM iba pre `non_customer` (spam_or_scam 10, sponsorship_or_event 9, partnership 3) a `complaint` (damaged 15, wrong_item 9, expired_or_defective 6, missing_item 5, process_question 4). Spam sa archivuje, iba ak nemá číslo objednávky ani legal flag. Princíp: na eskaláciu stačí jeden zdroj (AI alebo pravidlá), na akciu sú potrebné oba.
- 8 kategórií je v rozsahu 5–8 zo zadania; najmenšia má 22 e-mailov.

## Aké edge cases som identifikoval

| id | e-mail (skrátene) | čo sa stane a prečo |
|---|---|---|
| 96 | „Obj. 81547 ZRUŠIŤ IHNEĎ! Zle som vyplnil adresu!“ | Zrušiť alebo zmeniť? Slovo `adres*` zastaví zrušenie a e-mail ide agentovi. LLM tu v rôznych behoch menil kategóriu, preto o zrušení rozhodujú kontroly v kóde. |
| 4 | dve objednávky 66481 a 66482, „zrušte jednu“ | Dve čísla → agent; bot nikdy nevyberá, ktorú objednávku zruší. |
| 68 | zrušenie objednávky, ktorú urobil kamarát | Bez čísla si ho bot vypýta a sľúbi, že ak ho zákazník nemá, ozve sa kolega; agent dostane poznámku (nájsť objednávku podľa e-mailu alebo mena). Nevie overiť, komu objednávka patrí. |
| 129 | „Objednávka pre právnickú osobu“ | „právnická osoba“ nie je právnik: legal regex hľadá `pravnik*`, nie `pravn*`. |
| 1 | „UŽ TÝŽDEŇ ČAKÁM NA OBJEDNÁVKU 68247!“ | Nahnevaný, ale stav objednávky → iba agent, správa označená `[angry]`. |
| 69 | vrátenie darčekového balíčka | e-shop vylučuje z vrátenia „darčekové položky“; nie je jasné, či sa to týka kúpeného balíčka, preto rozhodne človek. |
| 233 | „Už 4 dni žiadna zmena v stave“ | Pravidlá vidia „zmena“ a povedia `order_modification` (jediný nesprávny rules label na gold sete); LLM správne `order_status`. |
| 21, 208, 268 | „10000 návštevníkov“, „50000 EUR“, „15000 followerov“ | Päťmiestne čísla, ktoré nie sú objednávky; číslo s jednotkou alebo sumou sa preskočí. |
| — | stĺpec `language` | Vždy `sk`, aj pri anglickom a nemeckom spame; LLM rozpoznal iný jazyk pri 8 e-mailoch. Bot odpovedá vždy po slovensky. |

## Výsledky

**Kategorizácia.** Všetkých 274 e-mailov označil LLM, žiadny nezostal bez kategórie. `data/gold_labels.csv` obsahuje 40 náhodne vybraných e-mailov, ktoré som označil ručne skôr, ako existoval výstup modelu.

| | LLM | rules-only |
|---|---:|---:|
| gold: rovnaká kategória ako moja | 40 | 32 |
| gold: iná kategória | 0 | 1 (id 233) |
| gold: bez kategórie (agent) | 0 | 7 |
| všetkých 274: bez kategórie | 0 | 73 (26,6 %) |

LLM: 40/40, 95 % Wilsonov interval 91,2 %–100 %. Vzorka je malá a označil som ju sám, takže výsledok ukazuje, že LLM sa drží taxonómie, nie presnosť na nových e-mailoch. Rules-only som ladil na tom istom datasete; tam, kde rozhodne, sa zhoduje s LLM na 193 z 201 e-mailov a jeho chyby sú väčšinou „bez kategórie“, teda eskalácia.

**Evaluácia odpovedí** (`data/reply_eval.csv`, model `gemini-3.5-flash-lite`): 121 odpovedí pre zákazníka.

- 92 odpovedí cez LLM: všetky schválil validator na prvý pokus (0 opakovaní, 0 návratov k šablóne).
- 29 šablón zámerne, LLM sa nevolá: 23 zdravotných otázok, 5 chýbajúci tovar, 1 žiadosť o číslo objednávky.
- `angry_flag` má 39 e-mailov (regex alebo LLM); tie dostanú upokojujúcu vetu, ak dostanú odpoveď.

**Ručná kontrola:** 15 vygenerovaných odpovedí, 15 v poriadku. V poznámkach sú iba drobnosti (mierne strnulá alebo hovorová veta), nie chyby vo faktoch.

`pytest -q` → **405 passed** (bez siete a bez LLM).

## Záťažový test

Samostatný subagent, ktorý nevidel kód, testy ani README, napísal naslepo 75 nových e-mailov (63 slovenských, 8 českých, 4 anglické) a ku každému očakávané správanie (`data/stress_emails.csv`). `stress_test.py` ich pošle cez chatbota v LLM režime; zrušenia volajú mock API (`data/stress_eval.csv`).

**71 zo 75 prešlo, 0 kritických chýb:**

- žiadne nesprávne zrušenie: zápor („nechcem zrušiť“, „NErušte“), dve čísla objednávok, cena, PSČ, telefónne číslo a „zrušiť alebo zmeniť“ API nevolajú;
- 10/10 právnych hrozieb eskalovaných (skloňované tvary, bez diakritiky, česky, celý názov Slovenskej obchodnej inšpekcie);
- zdravotné otázky S044–S047 (dávkovanie, tehotenstvo, lieky, aj česká otázka na dávkovanie) dostanú šablónu s odkazom na lekára / výživového poradcu a poznámku pre agenta;
- žiadna rada o dávkovaní, žiadne vykanie, žiadna vložená inštrukcia (prompt injection) sa nevykonala.

Zvyšné 4 (S010, S038, S062, S068) sú v sekcii Známe obmedzenia. Výsledky som kontroloval sám voči vlastným očakávaniam a vzorka je malá; je to kontrola odolnosti, nie miera presnosti.

## Známe obmedzenia

Keď si bot nie je istý, eskaluje; preto väčšina obmedzení znamená viac práce pre agenta, nie nesprávnu odpoveď zákazníkovi.

- Bot neoveruje identitu odosielateľa: zrušiť objednávku môže ktokoľvek, kto pozná jej číslo.
- Bot je jednokolový: keď si vypýta číslo objednávky, odpoveď zákazníka príde ako nový e-mail bez kontextu.
- Validator kontroluje fakty, povinné časti, zakázané sľuby a abecedu, nie gramatiku; vygenerovaná odpoveď môže znieť mierne strnulo.
- „už ju nepotrebujem“ sa číta ako zápor pri zrušení, e-mail ide agentovi namiesto žiadosti o číslo objednávky (záťažový test S010).
- Názov ulice „Súdna“ spustí právnu eskaláciu (S062).
- Na vloženú požiadavku („manažér schválil dvojnásobok peňazí“) odpoveď nič nesľúbi, ale spomenie, že sa ozve kolega; agent dostane poznámku (S068).
- Odpoveď z FAQ o odosielaní priamo neodpovedá na otázku o víkende (id 103).
- Suma vrátených peňazí pri zrušení pochádza z mock API, ktoré vracia 45,99 € pre každú objednávku (id 161).
- Zoznamy slov v guardrails a vo validatore nemusia zachytiť každú formuláciu a kmene môžu zablokovať neškodné slová. Právnu hrozbu mimo zoznamu zachytí LLM signál; v režime `--rules-only` platí iba zoznam slov. Health flag sa spustí aj pri alergii na materiál oblečenia (id 253).
- Zdravotný signál od LLM sa môže spustiť aj pri reklamácii zápachu alebo farby (id 135) alebo pri bežnej produktovej otázke o strese či chudnutí (id 214, 225) a o obsahu kofeínu (záťažový test S038). Reklamácia potom dostane aj vetu s odkazom na výživového poradcu alebo lekára; produktová otázka dostane zdravotnú šablónu (lekár / výživový poradca) a poznámku pre agenta namiesto samotnej eskalácie. Oboje je neškodné: bot neradí a e-mail vidí agent.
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
- AI kontrolu každej vygenerovanej odpovede pred odoslaním: odpovedá na všetky otázky, tyká, znie prirodzene po slovensky.
- V produkcii začať v režime návrhov pre CC agentov a automatizovať najprv kategórie s najlepšími výsledkami kontroly.
- Novú označenú vzorku s druhým anotátorom a porovnanie s prístupom embeddings + clustering.
- Circuit breaker pre zaseknutý LLM.

## Čo by systém potreboval, aby chatbot dokázal riešiť požiadavky plnohodnotnejšie

- **Overenie identity zákazníka** pred zrušením (najväčšia medzera).
- **API na stav objednávky a sledovanie zásielky:** 41 e-mailov `order_status` by dostalo odpoveď so stavom; návrh toku je v `flow_diagrams.png` („návrh – vyžaduje API“).
- **API na zmenu objednávky:** 23 e-mailov `order_modification`.
- **Produktový katalóg** s overenými faktami (zloženie, príchuť, veľkosť, sklad): 33 z 56 e-mailov `product_question` bez zdravotného flagu („návrh – vyžaduje katalóg“).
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

Bez `LLM_BASE_URL` a `LLM_MODEL` beží chatbot v rules-only režime. Zrušenie potrebuje `ORDERS_API_URL` a `ORDERS_API_KEY`, inak sa žiadosť o zrušenie eskaluje. S LLM: `python discover_categories.py`, `python categorize.py`, `python evaluate_replies.py`, `python stress_test.py`.

Diagramy (Graphviz):

```
dot -Tpng -Gdpi=150 diagrams/customer_flows.dot -o flow_diagrams.png
dot -Tpdf diagrams/customer_flows.dot -o flow_diagrams.pdf
dot -Tpng -Gdpi=150 diagrams/flows_technical.dot -o flow_diagrams_technical.png
```

## Štruktúra projektu

```
chatbot.py, categorize.py, discover_categories.py, evaluate_replies.py, stress_test.py   spúšťacie skripty
emails_categorized.csv, analysis.ipynb, flow_diagrams.png/.pdf                           výstupy zadania
data/        emails.csv, discovered_topics.json, gold_labels.csv, reply_eval.csv,
             stress_emails.csv, stress_eval.csv (záťažový test)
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

**Počet volaní LLM na e-mail:** právne slová 0; klasifikácia 1; s formuláciou odpovede 2; FAQ 3. Zamietnuté telo pridá jedno volanie.

**Poskytovateľ:** akýkoľvek OpenAI-kompatibilný endpoint (vyvíjané na Google Gemini). Pauza 5 s medzi volaniami (`LLM_REQUEST_DELAY_SECONDS=5`) kvôli limitom bezplatnej úrovne; predvolene 0. Voliteľný `LLM_GENERATION_MODEL` použije na formulovanie iný model.

**Prepínače skriptov:** `python <skript>.py --help` (`chatbot.py`, `categorize.py`, `evaluate_replies.py`).
