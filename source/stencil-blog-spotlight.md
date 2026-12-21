In July [we wrote](https://stencil.so/blog/prewalk)
 that an agent's bill comes down to what it reads, `O(reads)`, and also mentioned that it is not something you can fix.

We haven't quite been able to give up on it, and after months spent on this research, today we are taking a big chunk of it back with the introduction of a new class of models we named **Spotlight**!

~20–30%token reduction

<100 mslatency

$30 / Binput

0output

Our first model of this kind is **Whiskers 1.0**. It reads up to a million tokens per question, generates none, and costs $30 per billion tokens read. Here's how its output differs from the classes you already know:

**LLMs**Write

1 prompt → 1 string

Free text for conversation or code. Length is capped; wording can vary between runs.

Median wall time

7.8 s

Per 1,000 outputs

$22.08

**System One**Decides

1 text × M questions → M answers

q1q2q3yesB4

Typed answers with calibrated probabilities for branching, classification, or routing. Jev allows up to [255 choices](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
 per question.

Median wall time

0.21 s

Per 1,000 outputs

$0.82

**Rerankers**Rank

N chunks × 1 query → N scores

One score per chunk. Chunks are read independently for second-stage retrieval.

Median wall time

0.68 s

Per 1,000 outputs

$3.39

**Spotlight**Points

N lines × M questions → N×M scores

q1q2q3

Scores every line in context. Brighter cells point to what to keep in logs, long documents, and tool output.

Median wall time

0.13 s

Per 1,000 outputs

$0.10

TypeSafe AI's [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
 let us take on problems in omp we had written off as too expensive for an LLM, and inspired us to give context management another shot. Its output is what held us back.

Jev produces discrete decisions—one typed answer per question you explicitly ask. That is great when you have a small set of questions to branch on, not when you need a continuous relevance signal over every line of a 500-line file or test log.

To approximate that with a decision model, you have to force the output shape into something it wasn't built for. You either ask a separate question per chunk—which multiplies the prompt as the chunks get finer (on the bash outputs below, Jev runs 4,903 tokens per output with a plain question per unit and 11,172 with a rubric, versus 2,116 for Whiskers)—or cram the chunks into a single `Choice`, which only gives you one winner at a time and runs into option-order bias ([Jev's own docs](https://docs.typesafe.ai/model-jaggedness#choice-option-order)
 note it leans toward options that come first).

What compaction actually wants is a continuous score across the whole input in one pass: every token weighted relative to every other, without having to pose N separate questions to get N numbers back.

The trick in our design that unlocks this was to output nothing at all: the result is instead read off the state of the attention heads, meaning for each token we feed in, we get one data point out. Given a query, they serve the function of being the highlighter. Since there is no reasoning involved, they are similarly bad at giving you reasoned answers, but with the right combination of query+input, they can follow along with _The Adventures of Sherlock Holmes_ and put the right paragraph in their top five for 7/9 plot questions. In addition to this, this capability is innately present within the **base model**, so there is no post-training involved.

Dictionary6,013 linesNovel2,606 linesCross-language11,108 linesLogs6,001 linesThread3,569 lines

Asklying outside on a warm afternoon soaking up the raysIn[Webster's Unabridged Dictionary, 1913](https://github.com/matthewreagan/WebstersEnglishDictionary)
 · every 17th of 102,217 headwords, at the offset that includes the target; definitions cut at 160 characters

L321 · top score

line 1line 6,013

Lines scored

6,013

Input tokens

187,081

Expected line

rank 1 of 6,013

Hottest passagelines 318–324

3180.02apprize: To appraise; to value; to appreciate.

3190.03appromt: To quicken; to prompt. \[Obs.\] To appromt our invention. Bacon.

3200.07approve: 1. To show to be real or true; to prove. \[Obs.\] Wouldst thou approve thy constancy Approve First thy obedience. Milton. 2. To make proof of; to demonstrate; to

3211.00apricate: To bask in the sun. Boyle.expected line

3220.03apsides: See Apsis.

3230.03aptotic: Pertaining to, or characterized by, aptotes; uninflected; as, aptotic languages.

3240.02aquarius: (a) The Water-bearer; the eleventh sign in the zodiac, which the sun enters about the 20th of January; -- so called from the rains which prevail at that season

Top 8 linesrank · line · score

13211.00apricate: To bask in the sun. Boyle.expected line

21,2650.31cubatory: Lying down; recumbent. \[R.\]

33,4100.30moted: Filled with motes, or fine floating dust; as, the air. "Moted sunbeams." Tennyson.

45,1950.23sunshine: 1. The light of the sun, or the place where it shines; the direct rays of the sun, the place where they fall, or the warmth and light which they give. But all s

54430.21awning: 1. A rooflike cover, usually of canvas, extended over or before any place as a shelter from the sun, rain, or wind. 2. (Naut.) That part of the poop deck which

620.20\-escent: A suffix signifying beginning, beginning to be; as, adolescent, effervescent, etc.

71,9870.20fervid: 1. Very hot; burning; boiling. The mounted sun Shot down direct his fervid rays. Milton. 2. Ardent; vehement; zealous. The fervid wishes, holy fires. Parnell. -

870.19a-mornings: In the morning; every morning. \[Obs.\] And have such pleasant walks into the woods A-mornings. J. Fletcher.

AskWho is the one person that ever beat Holmes?In[The Adventures of Sherlock Holmes, Project Gutenberg #1661](https://www.gutenberg.org/ebooks/1661)
 · the whole Gutenberg file, licence text included; each paragraph rejoined onto one line

L871 · top score

L276 · expected line, rank 2

line 1line 2,606

Lines scored

2,606

Input tokens

150,673

Expected line

rank 2 of 2,606

Hottest passagelines 868–874

8680.07“He said that you could solve anything.”

8690.06“He said too much.”

8700.19“That you are never beaten.”

8711.00“I have been beaten four times—three times by men, and once by a woman.”

8720.09“But what is that compared with the number of your successes?”

8730.14“It is true that I have been generally successful.”

8740.08“Then you may be so with me.”

Top 8 linesrank · line · score

18711.00“I have been beaten four times—three times by men, and once by a woman.”

22760.73And that was how a great scandal threatened to affect the kingdom of Bohemia, and how the best plans of Mr. Sherlock Holmes were beaten by a woman’s wit. He used to make merry over the cleverness of women, but I have not heard him do it of…expected line

3160.62To Sherlock Holmes she is always \_the\_ woman. I have seldom heard him mention her under any other name. In his eyes she eclipses and predominates the whole of her sex. It was not that he felt any emotion akin to love for Irene Adler. All e…

42600.48“MY DEAR MR. SHERLOCK HOLMES,—You really did it very well. You took me in completely. Until after the alarm of fire, I had not a suspicion. But then, when I found how I had betrayed myself, I began to think. I had been warned against you m…

52640.47“IRENE NORTON, \_née\_ ADLER.”

65000.45“Ah,” said he, “I forgot that I had not seen you for some weeks. It is a little souvenir from the King of Bohemia in return for my assistance in the case of the Irene Adler papers.”

79600.42“Then what are they? Who is this K. K. K., and why does he pursue this unhappy family?”

85930.42I had had so many reasons to believe in my friend’s subtle powers of reasoning and extraordinary energy in action that I felt that he must have some solid grounds for the assured and easy demeanour with which he treated the singular myster…

AskWhere does the bishop let the thief keep the stolen silver and give him the candlesticks too?In[Les Misérables, tome I: Fantine, Project Gutenberg #17489](https://www.gutenberg.org/ebooks/17489)
 · the whole Gutenberg file as downloaded, hard-wrapped lines and licence text included

L5,008 · top score

line 1line 14,399

Lines scored

11,108

Input tokens

216,365

Expected line

rank 1 of 11,108

Hottest passagelines 5,003–5,012

5,0030.05inarticulée et comme s'il parlait dans le sommeil.

5,0050.14\--Oui, on te laisse, tu n'entends donc pas? dit un gendarme.

5,0070.14\--Mon ami, reprit l'évêque, avant de vous en aller, voici vos

5,0081.00chandeliers. Prenez-les.expected line

5,0100.53Il alla à la cheminée, prit les deux flambeaux d'argent et les apporta à

5,0110.37Jean Valjean. Les deux femmes le regardaient faire sans un mot, sans un

5,0120.12geste, sans un regard qui pût déranger l'évêque.

Top 8 linesrank · line · score

15,0081.00chandeliers. Prenez-les.expected line

24,9810.68de vous voir. Et bien mais! je vous avais donné les chandeliers aussi,

33,6640.65chambre à coucher de monseigneur les deux chandeliers d'argent qu'elle

45,0100.53Il alla à la cheminée, prit les deux flambeaux d'argent et les apporta à

54,9830.50cents francs. Pourquoi ne les avez-vous pas emportés avec vos couverts?

610,2100.48que les flambeaux, comme souvenir, se glissa de ville en ville, traversa

710,2290.46gardé les chandeliers de l'évêque, porté son deuil, appelé et interrogé

81,6120.46bijoux de la cathédrale d'Embrun, que les voleurs lui avaient donnés.

AskWhich datanode ran out of disk space?In[loghub HDFS\_2k.log](https://github.com/logpai/loghub/blob/master/HDFS/HDFS_2k.log)
 · the 2,000-line loghub sample repeated 3 times, plus one ERROR line planted by the generator at line 4,218

L4,218 · top score

line 1line 6,001

Lines scored

6,001

Input tokens

548,528

Expected line

rank 1 of 6,001

Hottest passagelines 4,215–4,221

4,2150.01081110 012522 5491 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk\_-5569558931000121451 terminating

4,2160.02081110 012753 5586 INFO dfs.DataNode$PacketResponder: PacketResponder 2 for block blk\_-4566099704755845087 terminating

4,2170.01081110 012835 5558 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk\_-8093500164295459838 terminating

4,2181.00081110 012835 5412 ERROR dfs.DataNode$DataXceiver: 10.251.67.4:50010:DataXceiver: java.io.IOException: No space left on deviceplanted line

4,2190.47081110 012855 5509 INFO dfs.DataNode$PacketResponder: Received block blk\_-3787594914477940893 of size 67108864 from /10.251.71.16

4,2200.09081110 012857 5605 INFO dfs.DataNode$PacketResponder: Received block blk\_426381928692704514 of size 67108864 from /10.251.122.38

4,2210.17081110 013125 27 INFO dfs.FSNamesystem: BLOCK\* NameSystem.allocateBlock: /user/root/randtxt/\_temporary/\_task\_200811092030\_0003\_m\_001095\_0/part-01095. blk\_-7413910507260978729

Top 8 linesrank · line · score

14,2181.00081110 012835 5412 ERROR dfs.DataNode$DataXceiver: 10.251.67.4:50010:DataXceiver: java.io.IOException: No space left on deviceplanted line

21,7650.91081111 080934 19 INFO dfs.FSNamesystem: BLOCK\* ask 10.250.14.38:50010 to replicate blk\_-7571492020523929240 to datanode(s) 10.251.122.38:50010

3730.53081109 213837 19 INFO dfs.FSDataset: Deleting block blk\_1781953582842324563 file /mnt/hadoop/dfs/data/current/subdir5/blk\_1781953582842324563

44,2190.47081110 012855 5509 INFO dfs.DataNode$PacketResponder: Received block blk\_-3787594914477940893 of size 67108864 from /10.251.71.16

5740.44081109 213847 2552 INFO dfs.DataNode$DataXceiver: 10.251.194.213:50010 Served block blk\_-7724713468912166542 to /10.251.203.80

63,7650.40081111 080934 19 INFO dfs.FSNamesystem: BLOCK\* ask 10.250.14.38:50010 to replicate blk\_-7571492020523929240 to datanode(s) 10.251.122.38:50010


7780.39081109 214043 2561 WARN dfs.DataNode$DataXceiver: 10.251.30.85:50010:Got exception while serving blk\_-2918118818249673980 to /10.251.90.64:

82920.39081110 020724 29 INFO dfs.FSNamesystem: BLOCK\* NameSystem.delete: blk\_2568309208894455676 is added to invalidSet of 10.251.31.160:50010

AskWhose parent's brain scan could not be read remotely during the outage?In[Hacker News thread 41002195, the CrowdStrike outage](https://news.ycombinator.com/item?id=41002195)
 · one comment per line in thread order, paragraph breaks as ¶; the first 3,569 of 3,767 comments, which is what fits in the 1 MiB one request reads

L1,059 · top score

line 1line 3,569

Lines scored

3,569

Input tokens

261,125

Expected line

rank 1 of 3,569

Hottest passagelines 1,056–1,062

1,0560.13\[hnthrow289570\] The CEO says it isn't and we believe them apparently

1,0570.08\[smileson2\] Insurance companies recommended them

1,0580.17\[cma\] This will go on for multiple days, but hundreds of billions would be >$36 trillion annualized if it was that much damage for one day. World annual GDP is $100 trillion.

1,0591.00\[HaZeust\] Yup - my mom went into the ER for stroke symptoms last night and was put under MRI. The MRI imaging could NOT be sent to the off-site radiologist and they had to come in -- turned out the MRI outputs weren't working at all. ¶ We…expected line

1,0600.11\[davidw\] I hope she's ok.

1,0610.24\[olwmc\] I wish your mother the best <3

1,0620.14\[HaZeust\] Thank you <3

Top 8 linesrank · line · score

11,0591.00\[HaZeust\] Yup - my mom went into the ER for stroke symptoms last night and was put under MRI. The MRI imaging could NOT be sent to the off-site radiologist and they had to come in -- turned out the MRI outputs weren't working at all. ¶ We…expected line

21,1790.95\[just\_1\_comment\] Yeah in Radiology we depend on Epic and a remote reading service called VRAD. VRAD runs on AWS and went down just after 0130 hrs EST. Without Epic & VRAD we were pretty helpless.

31,1970.91\[jmcgough\] ER worker here. It really depends on the details. If she was C-STAT positive with last known normal within three hours, you assume stroke, activate the stroke team, and everything moves very quickly. This is where every minute c…

4200.89\[paganel\] This was particularly interesting (from the reddit thread posted above): ¶ > A colleague is dealing with a particularly nasty case. The server storing the BitLocker recovery keys (for thousands of users) is itself BitLocker prote…

58390.89\[zamadatix\] There are plan B options like paper charting, downtime procedures, alternative communication methods and so on. So while you can write down a prescription and cut a person open you can't manually do things pull up the patient's…

61,1780.79\[jmcgough\] Every computer entered a bluescreen loop. We are dependent on Epic for placing orders, for nursing staff to know what needs to be done, for viewing records, for transmitting and interpreting radiology machines. It's how we know…

78510.74\[jmcgough\] We can definitely get local imaging with X-Ray and ultrasound - we use bedside machines that can be used and interpreted quickly. ¶ X-Ray has limitations though - most of our emergencies aren't as easy to diagnose as bullets or…

8340.71\[teeheelol\] Yeah in context we have about 1000 remote workers down. We have to call them and talk through each machine because we can't fix them remotely because they are stuck boot looping. A large proportion of these users are non-techni…

One request per example · Whiskers 1.0 at `med` · measured 2026-12-18

Finally, most importantly for us, they are an extremely good approximation of what a much more costly LLM, working on a coding task, _would_ have paid attention to—surely, thanks to it being derived from that exact same thing. They make excellent primitives for context management in a coding agent.

hotcoldonly if asked

Tool output · files, grep, test logs

Whiskers · 30 ms

Lines that matter

Folded · one ranged read away

Frontier model · 47% fewer tool tokens

Why 88% of your context is noise
--------------------------------

When we audited the billions of tokens of traces we generated for [`/prewalk`](https://stencil.so/blog/prewalk)
, reading files, search results, and command output was 88%. The agent greps a repo and gets 300 matches, or runs a test suite where 400 tests pass so that two can fail, and the frontier model has to pay attention to every single line.

Every harness today either truncates long output mechanically or passes it through. The former loses a turn to the agent reading deeper into the text (or worse, loses valuable information); the latter loses tokens.

Let's see it in action! Below are three real agent calls scored by Whiskers 1.0:

*   a 293-line Python source read,
*   a 183-line `pytest` failure,
*   a 68-line `scipy` traceback.

Source readdeepagents · filesystem.pyTest failurespack · pytest util/git.pyTracebackscipy · test\_interpolate.py

TASKFix GLOB\_TIMEOUT blocking wall-clock time until a runaway glob finishes.bug keptCALL`$ sed -n '1,85p;220,245p;1240,1350p' filesystem.py; ls tests/*file*; cat Makefile`

Spotlight cutFull heatmapHead + tail

KEEP66/293 lines · −73%

lowmedhighmax

▸… \[1–76\]76 lines folded · click to expand

770.02 "read\_file": "read",

780.34 "glob": "read",

790.11 "grep": "read",

▸… \[80–97\]18 lines folded · click to expand

980.06EMPTY\_CONTENT\_WARNING = "System reminder: File exists but has empty contents"

990.47GLOB\_TIMEOUT = 20.0 \# seconds

1000.07LINE\_NUMBER\_WIDTH = 6

▸… \[101–117\]17 lines folded · click to expand

1180.00

1190.35 def sync\_glob(

1200.08 pattern: Annotated\[str, "Glob pattern to match files (e.g., '\*\*/\*.py', '\*.txt', '/subdir/\*\*/\*.md')."\],

▸… \[121–122\]2 lines folded · click to expand

1230.08 ) -> ToolMessage:

1240.34 """Synchronous wrapper for glob tool."""

1250.12 resolved\_backend = self.\_get\_backend(runtime)

▸… \[126–142\]17 lines folded · click to expand

1430.20 ctx = contextvars.copy\_context()

1440.31 with concurrent.futures.ThreadPoolExecutor(max\_workers\=1) as executor:

1450.35 future = executor.submit(lambda: ctx.run(resolved\_backend.glob, pattern, path\=backend\_path))

1460.20 try:

1471.00 glob\_result = future.result(timeout\=GLOB\_TIMEOUT)target bug

1480.22 except concurrent.futures.TimeoutError:

1490.25 return ToolMessage(

1500.52 content\=f"Error: glob timed out after {GLOB\_TIMEOUT}s. Try a more specific pattern or a narrower path.",

1510.27 name\="glob",

1520.13 tool\_call\_id\=runtime.tool\_call\_id,

1530.14 status\="error",

1540.30 )

1550.10 if glob\_result.error:

1560.09 return ToolMessage(

1570.21 content\=f"Error: {glob\_result.error}",

1580.16 name\="glob",

1590.14 tool\_call\_id\=runtime.tool\_call\_id,

1600.23 status\="error",

1610.07 )

▸… \[162–162\]1 lines folded · click to expand

1630.08 paths = \_apply\_permissions\_to\_glob\_results(self.\_permissions, infos)

1640.36 return ToolMessage(

1650.08 content\=str(truncate\_if\_too\_long(paths)),

▸… \[166–166\]1 lines folded · click to expand

1670.11 name\="glob",

1680.27 status\="success",

1690.22 )

1700.00

1710.37 async def async\_glob(

1720.55 pattern: Annotated\[str, "Glob pattern to match files (e.g., '\*\*/\*.py', '\*.txt', '/subdir/\*\*/\*.md')."\],

1730.19 runtime: ToolRuntime\[None, FilesystemState\],

▸… \[174–190\]17 lines folded · click to expand

1910.20 tool\_call\_id\=runtime.tool\_call\_id,

1920.23 status\="error",

1930.06 )

▸… \[194–194\]1 lines folded · click to expand

1950.10 try:

1960.46 glob\_result = await asyncio.wait\_for(

1970.43 resolved\_backend.aglob(pattern, path\=backend\_path),

1980.61 timeout\=GLOB\_TIMEOUT,

1990.18 )

2000.34 except TimeoutError:

2010.21 return ToolMessage(

▸… \[202–206\]5 lines folded · click to expand

2070.13 if glob\_result.error:

2080.22 return ToolMessage(

2090.10 content\=f"Error: {glob\_result.error}",

▸… \[210–221\]12 lines folded · click to expand

2220.00

2230.28libs/deepagents/tests/unit\_tests/test\_file\_system\_tools.py

2240.21libs/deepagents/tests/unit\_tests/test\_file\_system\_tools\_async.py

2250.18libs/deepagents/tests/unit\_tests/test\_harness\_profiles.py

2260.80grep: libs/deepagents/tests/unit\_tests/test\_filesystem\_middleware.py: No such file or directory

2270.10.PHONY: format lint test tests integration\_test integration\_tests test\_watch benchmark bench bench-memory help run lint\_package lint\_tests check\_imports coverage type typecheck update-snapshots

▸… \[228–244\]17 lines folded · click to expand

2450.05test tests:

2460.26 uv run --group test pytest -n auto -vvv $(PYTEST\_EXTRA) --disable-socket --allow-unix-socket $(TEST\_FILE) \\

2470.14 --cov=deepagents \\

▸… \[248–290\]43 lines folded · click to expand

2910.04lint\_package: \## Lint only the package

2920.46/usr/local/bin/uv

2930.00

L147

On the `deepagents` read, Whiskers locks onto `future.result(timeout=GLOB_TIMEOUT)` at line 147. Head + tail at the same budget deletes the bug. On `spack`, it walks past git clone noise and twelve passing tests to the broken `.split()[2]` `IndexError`.

Thinking in layers, not tokens
------------------------------

Before a transformer writes a token, its attention heads sweep back over the prompt. Whiskers stops the forward pass before that token is emitted and reads where the heads looked.

With an LLM, a higher thinking level spends more output tokens. With Spotlight, it runs more layers before exiting.

**WHISKERS SIM**

low 12med 20high 28max 36

LAYERS RUN**12_/40_**70% skipped

HEADS READ**48**3 layers × 16 heads

SPEED · PRICE**223k _tok/s_**$30/B in · 31 ms

RANKING · KEPT**0.714 _· 56%_**

FORWARD PASSSTOPS AFTER L11

WRITER

LAYER

0123456789101112131415

L03

L07

L11

L15

skipped at low

L19

skipped at low

L23

skipped at low

L27

skipped at low

L31

skipped at low

L35

skipped at low

L39

never run on Spotlight (40th layer · before writer)

Strongest head: **L11H11**

weakstrong

Going deeper sharpens the ranking: on judged `omp` sessions, `low` keeps 56.4% of needed lines and `max` keeps 60.1%, against 48.0% for head + tail, while removing far more.

On 192 bash outputs where a strong model marked the lines the agent went on to need, we ran Jev, Whiskers, as well as Cohere, embeddings, and BM25, without a labeling rubric:

**LINE RANKING BENCHMARK**192 bash outputs · judge-marked needed lines · no rubric

Spotlight System One Retrieval Baseline

METHOD_0.50 · CHANCE__0.60__0.70__0.80_AUCΔ BASETOK / OUTLATENCY$/1K OUT

head + tailtruncation

0.593base—0 msfree

Cohere rerankrerank-5-pro

0.620+0.02730,6310.68 s$3.39

Qwen3 embedper-line

0.624+0.0311,8023.33 s$0.03

BM25local

0.639+0.046local7 msfree

Whiskers low12L · default

0.721+0.1282,11611 ms$0.10

Whiskers med20L

0.749+0.1562,11649 ms$0.20

Whiskers max36L

0.765+0.1722,11680 ms$0.33

Jev plainper-unit

0.766+0.1734,9030.21 s$0.82

Axis spans 0.50 (random) to 0.80 ROC AUC · dashed marker marks head + tail baseline (0.593)Med & max latency: sequential compute; others: end-to-end wall time

Jev and Spotlight get the exact same "most important line" phrasing. Whiskers @ `low` beats Cohere `rerank-5-pro` by 0.101 AUC at 1/34th the price.

So much for how it ranks. Does the agent still solve the task?

2,268 tasks, 27% cheaper
------------------------

We ran the same tasks from [SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/)
, [SWE-bench Pro](https://hub.harborframework.com/orgs/scale-ai/datasets/swe-bench-pro/2/readme)
, [SWE-rebench](https://hub.harborframework.com/orgs/swe-rebench/datasets/swe-rebench-leaderboard/latest/readme)
 (leaderboard and [July 2026](https://hub.harborframework.com/orgs/ibragim-badertdinov/datasets/swe-rebench-07-2026/1/tasks)
 sets), and [Terminal-Bench](https://github.com/harbor-framework/terminal-bench/tree/452bf305c6daa62fc59061d22133a7cbc7c1572e/tasks)
 with and without Spotlight in one batch.


Both arms had identical solve rates; however, the efficiency had a noticeable difference:

| benchmark | Δ tool-output tokens | Δ agent-model cost |
| --- | --- | --- |
| SWE-bench Verified | \-46% | \-21% |
| SWE-bench Pro | \-45% | \-28% |
| SWE-rebench | \-50% | \-32% |
| Terminal-Bench | \-38% | \-12% |
| All (2,268 tasks) | \-47% | \-27% |

Unimpressed by the synthetic benchmarks?

A/B-tested in the wild
----------------------

Across our live testing group of volunteer ompers, the cut translated into **20–30% less total token usage on average**, without changing anything else.

To know that number is Spotlight's doing, we ran a permanent randomized experiment inside `omp` itself, calculating savings while accounting for regression cases like later turns reading what was folded away.

Trimming tool output is where we started, but it is not the only thing a magic highlighter is good for. We quickly found other use cases!

omp find1M tokens · 1 call

Scores every filename in a repo in a single pass. No embeddings pipeline, no vector database, no stale index to rebuild after a branch switch.

handoffbillingws

_$_omp find "where does handoff verify codes?"

0.98apps/auth/handoff.go

0.86lib/stencilkit/identity/codes.go

0.71apps/auth/callback\_test.go

0.05apps/web/src/routes/about.tsx

1,420 files scored · 1 pass · 0 embeddings

/compact spotlightcold resume · verbatim

Waits until you type your next message, scores earlier turns against that exact follow-up, and drops the dead detours verbatim. No mushy prose summary.

next: locknext: css

_›_why did the migration lock time out?

T1

T2

T3

T4

T5

T6

T7

T8

T9

T10

4 turns kept verbatim · 6 cold detours dropped

omp spotpipe anything

`grep` if `grep` understood intent instead of regex. Point it at any file or pipe stdin and watch the relevant lines light up in place.

query: authquery: listen

_$_git diff | omp spot --query "auth check"

0.08 type Config struct {

0.99\+ if !verifySession(r, cookie) {

0.91\+ http.Error(w, "unauthorized", 401)

0.11 log.Printf("listening on %s", addr)

stdin · ~31 ms compute · 0 tokens generated

Try Spotlight today
-------------------

Spotlight is live today in [omp](https://omp.sh/)
 and [Tern](https://stencil.so/tern)
: sign in with Stencil and turn **Spotlight** on in `/settings`, or hit `POST /v1/spotlight` on [Stencil Cloud](https://cloud.stencil.so/)
 directly (lines in, scores out, zero data retention).

Unlimited Spotlight usage is included with all tiers of the [**omp pass**](https://pass.omp.sh/)
; pay-per-token API billing is coming soon.

If you're already on `omp`, we'd love for you to try it out:

*   **Tool-output shaping (opt-in):** head to `/settings` → **Tools → Developer** and turn on **Spotlight Experiment** (`spotlight.experiment.enabled`) to score and fold long outputs across every tool.
*   **Semantic `find` (opt-in):** the same **Spotlight Experiment** toggle switches filename ranking in the `find` tool and `omp find` over to Spotlight.
*   **Compaction (on by default for cold resumes):** already wired into **Settings → Context → Compaction** as the default cold-resume idle compaction method; run `/compact spotlight` on demand or adjust its budget under **Spotlight Target Tokens**.
*   **Shell highlighting:** run `omp spot` straight from the terminal on any file or piped output once you're signed in with Stencil.

Whiskers 1.0 can only point—we'd love to hear what you point it at! If you find a cool use case, or if you or your company are interested in building with Spotlight, reach out at **[hello@stencil.so](mailto:hello@stencil.so)
**.
