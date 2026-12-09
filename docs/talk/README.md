# The Tracer talk, December 9

The in-class presentation for CAI 5724: the run of show, the slides, and both speakers' lines. It runs 15:00, the length of the slot, with a title and fourteen slides. Each slide carries one idea, one picture and an "In plain terms" line, so a first-time viewer gets it in about five seconds.

- **Slides:** `docs/talk/index.html`, published at <https://scalinity.github.io/Tracer/talk/>. Everything the talk shows plays inside this one page: the 3D demo as a video on slide 4 and the Beat Tracer game, live, on slide 5. Nothing else needs to be opened, so one shared screen carries the whole talk.
- **Script:** `docs/talk/script.html`, published at <https://scalinity.github.io/Tracer/talk/script.html>. It is this file as a reading page: each speaker's part with the slide beside it, its time, and its plain-terms line. It prints as one PDF.
- **Demo:** <https://scalinity.github.io/Tracer/demo/>, the phone page. The class plays Beat Tracer on their phones from slide 5's QR code.
- **Speakers:** Daniel Escalante and Karissa Kocourek. Both parts are written out word for word; either of us may change the wording. Daniel carries the technical part, so the speaking time leans to Daniel: 580 words for Karissa over slides 1, 2, 5, 6, 9, 12 and 13, and 911 for Daniel over slides 3, 4, 5, 7, 8, 10, 11 and 13, about 39 and 61 percent. The talk changes speaker eight times.

Every headline is eight words or fewer, and the detail is in the lines below. Every technical slide says the same thing in plain terms, on screen and in the script. The numbers from the demo and its results come from synthetic data that had no clinical review, and each slide that shows the demo or one of its numbers says so on screen. The others are not synthetic: the 60-minute urine window and the 44 policy rows come from Karissa's policy table and the guidelines it cites, and the 62% from a published audit. "Where the numbers come from" below gives the source of each.

## What the course asks for

From the revised guidelines (`docs/course/ai-design-project-guidelines.pdf`):

- About 15 minutes per team, in any format, covering three things: a brief discussion of the problem, an overview of the AI prototype and how it helps, and a hands-on class activity with the prototype.
- The interactive demo should take about 10 minutes and must be reachable at a public URL.
- The prototype does not have to be finished by the talk, but it has to work.

The rubric gives the talk 10 points: a clear narrative for a mixed audience (2), the rationale for the design (2), a correct understanding of how the system works (2), and class engagement and answers to questions (4). The hand vote opens the talk, Beat Tracer puts the class's hands on the prototype early, and the questions get the last 0:45.

## Run of show

The story runs in this order: the problem, what Tracer does, watch it work, play against it, how v2 was built, how TracerNet works, watch it think, the fair test, does it work, how it grew from a formula to a network, its limits, take-home, questions.

| Clock | Slide | Beat | Who | On the screen | The room is |
|---|---|---|---|---|---|
| before 0:00 | 0 | Title | | Title slide, with the talk's beats colored by speaker | settling in |
| 0:00 to 1:00 | 1 | A specimen goes silent | Karissa | The hand vote: a collection scan, then silence, marked at 15 minutes, 30 minutes and 1 hour | voting with hands |
| 1:00 to 1:50 | 2 | Why it matters | Karissa | The 60-minute window for unpreserved urine, drawn as a bar that runs out | listening |
| 1:50 to 2:40 | 3 | What Tracer does | Daniel | Three questions, every 5 minutes: will it miss, where is it, who should look | listening |
| 2:40 to 3:40 | 4 | Watch it work | Daniel | The 3D demo, as a one-minute video inside the slide | watching |
| 3:40 to 6:10 | 5 | Beat Tracer | Daniel, then Karissa | QR code for the seeded game and the one-line rule, with the game live beside it | playing on phones |
| 6:10 to 7:10 | 6 | The v2 lab weeks | Karissa | How v2 was made: an AI model writes a lab week, our simulator plays it out | listening |
| 7:10 to 8:10 | 7 | How TracerNet works | Daniel | TracerNet's four inputs and its one forecast | listening |
| 8:10 to 9:55 | 8 | Watch TracerNet think | Daniel | The stalled tube from slide 4, replayed from TracerNet's stored outputs: what it reads, the network lighting up, its risk rising, and why it alerted | watching |
| 9:55 to 10:40 | 9 | A fair test | Karissa | The fair test as a timeline: rule first, fresh weeks, scored once | listening |
| 10:40 to 11:40 | 10 | Does it work | Daniel | One chart: minutes of warning for TracerNet, our survival model and a simple deadline rule | listening |
| 11:40 to 12:30 | 11 | From formula to network | Daniel | Three versions: v1 a statistical formula, v2 the neural network, v3 designed but not built | listening |
| 12:30 to 13:30 | 12 | Limits | Karissa | Four limits and the next step | listening |
| 13:30 to 14:15 | 13 | What we would tell a lab | Daniel, then Karissa | One take-home line from each speaker | listening |
| 14:15 to 15:00 | 14 | Questions | Both | The phone page's QR code, the short explainer and the repository | asking |

Minute by minute, for whoever keeps time:

| Minute | What should be happening |
|---|---|
| 0 | Karissa opens with the hand vote. |
| 1 | Karissa on why it matters. Daniel on what Tracer does at 1:50. |
| 2 | Daniel's three questions. The 3D video starts at 2:40. |
| 3 | The video ends. Daniel puts the Beat Tracer code up at 3:40. Phones out. |
| 4 | Rounds under way; Daniel plays along on the slide. |
| 5 | Last round. Karissa's debrief at about 5:40. |
| 6 | Karissa on the v2 lab weeks at 6:10. |
| 7 | Daniel on TracerNet at 7:10. |
| 8 | Daniel's replay of TracerNet thinking at 8:10. |
| 9 | The replay's last lines. Karissa on the fair test at 9:55. |
| 10 | Karissa's fair test. Daniel's result at 10:40. |
| 11 | Daniel's result. Daniel on the three versions at 11:40. |
| 12 | Daniel's versions. Karissa on the limits at 12:30. |
| 13 | Karissa's limits. Take-home messages at 13:30. |
| 14 | Questions from 14:15. Stop at 15:00 even mid-question, and offer to talk after. |

If the talk runs long, cut in this order: the second Beat Tracer round (Daniel plays one round, then Karissa asks for hands), then the answer from the room in the debrief, then Daniel's last sentence on slide 8 ("Last, we built it simple first, and kept each part only if it earned its place."), then Daniel's sentence on one alert a shift on slide 10, then Daniel's last sentence on slide 13 ("And it runs on the scans a lab already has."), which slide 3 already said. Never cut the result chart or the limits.

## Before the talk

The slides run on the M5, whose screen is shared. The script is read from a second laptop, the M1. Nothing on the M5 changes window during the talk.

1. Turn on Do Not Disturb on both laptops.
2. On the M5, open the slides in a Chrome window with no toolbar: `open -na "Google Chrome" --args --app=https://scalinity.github.io/Tracer/talk/`. Press **Cmd-0**, since Chrome remembers a zoom level for each site, then **F** for full screen.
3. Share the M5's whole screen at its own resolution, not mirrored to 1080p, so the small labels inside the slide 4 video stay readable. After the share starts, come back to the slides with **Cmd-Tab**, not a click, since a click moves to the next slide. Until then the arrows and the clicker go to the sharing app, so check that the right and left arrows move the slides.
4. Step through all fifteen slides once, so the video and the game have loaded, then press **Home** to go back to the title. Home also puts the game back to its first round if anyone played it. A reload (**Cmd-R**) after this drops what was loaded, so step through again after one.
5. Try the clicker both ways. On many clickers the start or stop button sends F5 or Esc, which leaves full screen; if that happens, press **F**.
6. On the M1, open the script: <https://scalinity.github.io/Tracer/talk/script.html>, or the PDF copy. The slides and the script do not follow each other across two laptops, so each speaker keeps their place by the slide numbers in the script. The script's **Follow** button, off at first, scrolls to each beat as the talk clock reaches it.

Daniel advances every slide from the M5, with the clicker or the right arrow: at the last sentence of each beat, and on Karissa's slides at Karissa's last sentence. Daniel moves to slide 1 as Karissa says "Good afternoon."

Slide keys: right arrow, space, Page Down or a click for next (on slide 5 a click belongs to the game, so use the right arrow there); left arrow or Page Up for back; **Home** and **End** for the first and last slide; **F** full screen; **N** notes on this screen and **P** a presenter window with the notes and the clock, both for rehearsal: in full screen they do nothing, and the controls that appear with the mouse stay hidden, so none of them can reach the shared screen; **R** plays the slide on screen again from its start, for the title before the talk begins; **S** starts or resets the talk clock; the number keys 0 to 9 jump to slides 0 to 9; for 10 to 13, press **End** for slide 14, then the left arrow. A slide clicker that sends Page Down and Page Up works too.

Slide 4 plays its video from the start each time the slide opens, and holds on the last frame until the next slide. On a laptop the slides keep the whole video in memory once it has loaded, a few seconds after they open, so a network that drops mid-talk cannot stop it. On slide 5, the game is live inside the slide: click it to play. After playing, the right arrow still moves on. Slide 8 replays TracerNet's stored outputs by itself each time it opens, one 5-minute step every 3.5 seconds, and holds on the last step; it needs no network.

The backups: the phone hotspot, and an offline copy of `docs/` on the M5. The slides and the video open straight from disk, but the live game needs a server, so serve the copy first and open <http://localhost:8000/talk/>:

```sh
cd docs && python3 -m http.server 8000
```

## Slides and speaker notes

Words in brackets are stage directions, not lines. Both speakers' lines are written out. The word counts assume about 130 words a minute, a classroom pace with pauses.

### Slide 0 · Title · on screen before the clock starts

**Screen:** Tracer, with a scan dot and a dotted line running off into silence. Tracer warns the lab when a specimen goes quiet. Daniel Escalante and Karissa Kocourek, CAI 5724, December 9. Under the title, a strip of the talk's beats in order, each as long as its minutes and colored by its speaker, so the split between the two speakers shows at a glance.

**Notes:** Nothing is said. Karissa starts when the instructor hands over.

### Slide 1 · A specimen goes silent · 0:00 to 1:00 · Karissa

**Screen:** "A specimen goes silent." When would you start to worry? A collection scan, a dotted silence marked at 15 minutes, 30 minutes and 1 hour, and an empty circle where the receipt scan should be.

**In plain terms:** A tube is scanned when it leaves the patient and again when the lab gets it. In between, nobody knows where it is.

**Karissa:**

Good afternoon. I'm Karissa Kocourek, a clinical microbiology scientist, and this is Daniel Escalante. Every specimen is scanned twice: once when it's collected, and once when the lab receives it. In between, nothing is recorded. So, a quick vote. A urine specimen was collected, and the lab still hasn't seen it. Hands up if you'd start to worry at fifteen minutes. At thirty. At an hour.

[Pause for each show of hands.]

That guess is the one Tracer makes, for every specimen, all day.

[About 80 words.]

### Slide 2 · Why it matters · 1:00 to 1:50 · Karissa

**Screen:** "Every specimen is on a clock." 60 minutes for unpreserved urine at room temperature, drawn as a bar that runs out at a red line. Missed means collecting it again. 62% of lab errors happen before testing. Source: the IDSA and ASM guides and one stat laboratory's audit.

**In plain terms:** If urine sits out too long, bacteria keep growing and the result can't be trusted. The patient has to give a new sample.

**Karissa:**

Why does that matter? In microbiology, every specimen is on a clock. Unpreserved urine has about an hour at room temperature. After that, the bacteria keep growing and the colony count stops meaning anything. Spinal fluid has to come straight to the lab. When a window is missed, the specimen is usually rejected and collected again: another needle stick or another lumbar puncture, and hours of delay. Most lab errors happen before testing starts, about 62 percent in one audit. And today, a missing specimen is usually noticed only when someone calls asking for the result.

[About 95 words.]

### Slide 3 · What Tracer does · 1:50 to 2:40 · Daniel

**Screen:** "Every 5 minutes, Tracer asks three questions." Three pictures: will it miss its deadline (silence running past where trips like it usually arrive), where is it likely (three places, the likeliest drawn largest), who should go look (an alert bell).

**In plain terms:** Tracer is an early-warning system. It uses only the scans a lab already has, and flags late tubes while there is still time to find them.

**Daniel:**

Thanks, Karissa. Tracer watches that silence. Every five minutes, for every specimen the lab is still waiting on, it asks three questions. First: how likely is this one to miss its deadline, given how long it's been quiet and how trips like it usually go? Second: where is it most likely to be: still on the ward, in the tube system, or stuck at a tube station? Third: who should go and look? When the risk crosses a line, Tracer alerts the person who can check that place, while there's still time. It needs no new hardware, only the scans the lab already records.

[About 100 words.]

### Slide 4 · Watch it work · 2:40 to 3:40 · Daniel

**Screen:** "Watch Tracer catch a stalled tube." A one-minute video of the 3D demo plays inside the slide: the stalled tube, its alert at 25 minutes, and 95 minutes of warning.

**In plain terms:** The white capsule is the real tube. The glow is Tracer's best guess of where it is. The bar is the risk that it arrives too late.

**Daniel:**

Here's one specimen in our 3D demo. The white capsule is where the tube really is. The glow is where Tracer thinks it is, because Tracer never sees the tube itself. The clock at the bottom counts minutes since it left the ward, and the bar is the risk that it misses its two-hour deadline.

[Point at the bar as it climbs. The alert fires about 27 seconds in; say the next part once it shows.]

The tube gets stuck at a tube station, and no scan comes. At twenty-five minutes of silence the risk crosses the line, and Tracer raises the alert: check the tube station. That's ninety-five minutes before the deadline. Someone finds it, and it's scanned in at sixty-eight minutes, well inside its window. That alert is TracerNet's own, on synthetic data.

[About 115 words. The video starts by itself when the slide opens; the end card shows at about 51 seconds and holds on its last frame. If asked why the small dial reads 72: it counts minutes since the tube left the ward, so it keeps going after the scan at 68.]

### Slide 5 · Beat Tracer · 3:40 to 6:10 · Daniel, then Karissa · hands-on

**Screen:** "Beat Tracer." The QR code for the seeded game, so everyone plays the same rounds, and the rule in one line: One will be late. Tap it before Tracer does. Beside it, the game itself, live inside the slide, which Daniel plays on the shared screen. Daniel's copy plays other rounds than the room's, so the shared screen never gives away which tube is late.

**In plain terms:** Six tubes leave. One will be late. Spot it before the computer does. Too early and you may pick wrong; too late and there's no warning.

**Daniel:**

Now you get to compete with it. Scan this code; everyone gets the same rounds. Each round, six specimens leave, and one will be late. Tap it before Tracer does. You get one tap a round. Tap too early and you may pick the wrong one. Wait too long, and you've given no warning. I'll play along up here. Go.

[About 60 words. Play two rounds on the slide, about a minute and a half.]

**Karissa:**

The end screen puts your warning next to Tracer's, on the same rounds. Hands up if you beat Tracer.

[Pause.]

What made you call it?

[Take one answer.]

That's the idea: the silence itself is telling you something. To teach a model to read that silence, we needed data that doesn't exist yet.

[About 55 words plus one answer from the room. Then Daniel moves on with the right arrow.]

### Slide 6 · The v2 lab weeks · 6:10 to 7:10 · Karissa

**Screen:** "We simulated 8,547 weeks of hospital labs." A pipeline in three steps: an AI model writes a lab week (hospital type, routes, staffing, what goes wrong), our simulator plays out every specimen, and out come the scans and the hidden truth. Eight kinds of hospital, and four kinds of week: normal, stressed, disrupted and rare edge cases.

**In plain terms:** Like a flight simulator for a lab. AI described thousands of different hospitals and bad days; our code played out every specimen, minute by minute.

**Karissa:**

No public dataset records where a specimen is between its two scans, so we built our own. Our first version was too tidy: every specimen traveled alone, as if the lab were empty. Tubes share routes, couriers run late, and a whole tube line can go down. So for version two, AI models wrote eight and a half thousand lab weeks, across eight kinds of hospital, from a rural critical access hospital to a cancer center, each with its own units, routes, staffing and bad days. Then our own code played out every specimen, under the policy table I built from published guidelines. All of it is synthetic, and none of it has had clinical review.

[About 115 words.]

### Slide 7 · How TracerNet works · 7:10 to 8:10 · Daniel

**Screen:** "TracerNet reads the whole lab." Four inputs flow into one network: this specimen (its type, deadline and silence), the lab's last 3 hours in 5-minute steps, up to 16 specimens that left with it, and how this lab's trips usually go. Out comes a forecast of when the receipt scan will come, including never; the share after the deadline is the risk.

**In plain terms:** Like a traffic app: it can't see your car, but if every car that left with you has arrived and yours hasn't, something's wrong.

**Daniel:**

On those lab weeks we trained TracerNet, a neural network, and it's now Tracer's main model. Every five minutes it looks at four things. The specimen itself: its type, its deadline, and how long it's been quiet. The whole lab over the last three hours: how busy it is and what's piling up. Up to sixteen specimens that left around the same time: if they've all arrived and this one hasn't, that's a bad sign. And how this lab's trips usually go. From all of that, it predicts when the receipt scan will come, including never. The chance it comes after the deadline is the risk you saw on the bar. We train three copies and average them, so no single lucky run decides.

[About 125 words.]

### Slide 8 · Watch TracerNet think · 8:10 to 9:55 · Daniel

**Screen:** "Watch TracerNet think, every 5 minutes." The stalled tube from slide 4, replayed from TracerNet's stored outputs one 5-minute step at a time. On the left, what it reads, with the silence counting up. In the middle, a drawn network, a picture of the idea rather than its real layers, whose circles light up layer by layer at each step, and under it the count of its learned weights, 417,369. On the right, its risk of missing the deadline, drawn as a rising line. At 25 minutes the line crosses the alert line and its reasons appear: 4 specimens from the same emergency department are still out, and the one sent with it arrived.

**In plain terms:** A neural network is layers of small sums, with weights tuned on millions of examples. Here it watches one tube go quiet.

**Daniel:**

Here's TracerNet replaying the stalled tube from the video, five minutes at a time. On the left is what it reads. That becomes numbers, the numbers flow through the network in the middle, and out comes the chance this tube misses its deadline.

At twenty-five minutes it crosses the alert line. The risk is still small, but the line sits where a lab gets about six alerts a shift. And it says why: four specimens from the same emergency department are still out, and the tube sent with it has arrived.

So what is a neural network? Each circle adds up the numbers coming in, each multiplied by a weight, and passes the result on. Each copy of TracerNet has about four hundred seventeen thousand weights, and we wrote none of them. Training set them: it guessed, checked what really happened, and nudged every weight a little. Twenty million guesses a round, for twenty rounds.

Two things are new. The usual survival networks assume every tube shows up eventually; TracerNet also gives the chance it never does. And it reads the whole lab, using attention, the idea inside ChatGPT, to compare this tube with the ones that traveled with it. Take the rest of the lab away, and it gives about a minute and a half less warning. Last, we built it simple first, and kept each part only if it earned its place.

[About 230 words. The replay starts by itself when the slide opens: one step every 3.5 seconds, the alert at about 15 seconds, the last step, 65 minutes, at about 44 seconds, and then it holds.]

### Slide 9 · A fair test · 9:55 to 10:40 · Karissa

**Screen:** "We wrote the test before we ran it." A timeline: the first rule could not tell any method apart; the second rule written down; 776 new lab weeks made; scored once; passed.

**In plain terms:** Like a clinical trial that registers its goal before it enrolls anyone: no moving the goalposts after seeing the results.

**Karissa:**

How do you know a model really works, and that we didn't just keep testing until it looked good? You do what a clinical trial does: write down the goal before you see the data. Our first rule couldn't tell any method apart, so we wrote a second one, in advance. TracerNet had to give more warning than every simpler method, without more false alarms per alert and without ranking risk any worse. Then we made seven hundred seventy-six new lab weeks no one had seen, and scored them exactly once.

[About 95 words.]

### Slide 10 · Does it work · 10:40 to 11:40 · Daniel

**Screen:** "TracerNet gives the most warning." One chart: minutes of warning per late specimen, at 6 alerts a shift. TracerNet 23.3, our survival model 13.6, a simple deadline rule 7.6. 776 fresh synthetic lab weeks, scored once.

**In plain terms:** A late tube got about 23 minutes of heads-up from TracerNet, against under 8 from a simple timer. That is time to go and find it.

**Daniel:**

So, does it work? We measured what a lab would actually feel: minutes of warning per late specimen, at six alerts a shift. TracerNet gave twenty-three minutes. Our earlier survival model gave about fourteen, and a simple deadline rule under eight. It passed every condition Karissa described, on the first and only look: it ranked risk better, and fewer of its alerts were false alarms. It isn't magic. At six alerts a shift, about half its alerts still go to specimens that arrive in time, and it still misses most late ones. Allow one alert a shift instead, and the warning drops to about three minutes. That trade is the lab's choice.

[About 110 words.]

### Slide 11 · From formula to network · 11:40 to 12:30 · Daniel

**Screen:** "From a formula to a network." Three versions in a row. v1, a formula: one tube at a time, 13.6 minutes of warning. v2, a neural network: it reads the whole lab, 23.3 minutes of warning. v3, proposed and drawn as a dashed plan: every waiting tube judged at once; not built, since it needs more GPU time.

**In plain terms:** Version one followed a formula we wrote. Version two learned its own patterns from thousands of practice lab weeks. Version three is designed, not yet trained.

**Daniel:**

How did a formula become a neural network? Version one was a statistical model: a survival formula we wrote by hand, with a few numbers fitted from data. It judges one tube at a time, by how long it's been quiet. Version two, TracerNet, learns its own patterns from those simulated lab weeks, and it reads the whole lab. That's where the extra ten minutes of warning came from. Version three is designed but not built: training it takes more GPU time than we had. It would read the lab's recent scans, judge every waiting tube together, and give each lab an alert budget sized to its staff.

[About 110 words.]

### Slide 12 · Limits · 12:30 to 13:30 · Karissa

**Screen:** "What Tracer cannot tell you yet." Four limits side by side: synthetic data, no clinical review; blind to leaks and wrong labels; about half the alerts are false; 10 of 44 policy rows are assumptions. Next: a real lab's scan log.

**In plain terms:** It works on practice data. Before any lab relies on it, it has to be checked on that lab's own specimens.

**Karissa:**

Here's what Tracer can't tell you yet. First, every specimen here is synthetic. Neither the data nor the model has had clinical review. Second, Tracer watches only time and place, so it can't see a tube that's leaking or mislabeled. Third, the false alarms: at six a shift, about half of TracerNet's alerts go to specimens that would have arrived in time, about three a shift. Fourth, the policy table behind every deadline has forty-four rows, and ten of them still have no published source, so they're marked as assumptions. The next step is the real test: a real lab's scan log, with real receipt scans.

[About 105 words.]

### Slide 13 · What we would tell a lab · 13:30 to 14:15 · Daniel, then Karissa

**Screen:** "What we would tell a lab." Two take-home lines, one under each speaker's name, and the limits in one line beneath them.

**In plain terms:** Tracer turns "we don't know where it is" into an early heads-up. The next step is proving it on a real lab's data.

**Daniel:**

Our take-home messages. From me: the silence between two scans isn't empty. A model that reads the whole lab, not just one tube, turned it into twenty-three minutes of warning per late specimen, more than any simpler method, on a test we wrote down first. And it runs on the scans a lab already has.

[About 55 words.]

**Karissa:**

And from me: a missed window costs a patient a second collection, so every minute of warning matters. But a tool like this has to be tested on a lab's own specimens before anyone trusts it. Thank you. We're happy to take your questions.

[About 45 words.]

### Slide 14 · Questions · 14:15 to 15:00 · Both

**Screen:** "Questions?" Under it, the title's sentence again: Tracer warns the lab when a specimen goes quiet. The phone page's QR code, and three addresses: scan to try it (the phone page), read it (the short explainer), code (the repository).

**Notes:** Take questions. Either of us can answer any of them; the prepared answers are below. Stop at 15:00 even mid-question, and offer to talk after.

## Prepared answers

The suggested speaker is in brackets. Either of us can take any of them. Keep each answer to two or three sentences, and say what we don't know.

1. **What if a scanner just misses a scan?** [Daniel] We didn't plant missed scans in the data, so that's a gap. A missed receipt scan would look like a late specimen, so Tracer would raise its risk and someone would check, which costs one alert.
2. **Why not just alert on everything after 30 minutes?** [Daniel] One time limit can't fit every specimen: the windows in our table run from 60 minutes for unpreserved urine to days for a swab in transport medium. Even our simple deadline rule waits a fixed share of each specimen's own window, and TracerNet gave about three times its warning.
3. **Why does the video's tube have two hours, when urine had one?** [Daniel] The tube in the video is a lung wash, and its window in our table is 120 minutes; unpreserved urine has 60. Tracer judges each specimen against its own window.
4. **What would someone actually do with an alert?** [Karissa] They'd go to the place Tracer names, like the tube station or the unit that collected it, and look. Who gets which alert is our assumption; a real lab would decide that itself, the way it decides who gets a critical-value call.
5. **Why trust lab weeks written by AI?** [Karissa] We don't trust any single one. The AI only describes each lab: its units, routes, staffing and bad days. Our code checks every description against limits and the policy table, drops the implausible ones, and plays out every specimen itself. No clinical reviewer has checked them yet, so they're practice data, not evidence about a real lab.
6. **Isn't it circular to test on data you generated?** [Daniel] Partly, yes. The fresh lab weeks came from the same generator, so a good result shows TracerNet learned the simulator's world, not that it works in a real lab. That's why the next step is a real lab's log with receipt scans.
7. **How did you build the neural network?** [Daniel] In four steps. The data: AI models wrote 8,547 lab weeks, and our simulator played out every specimen in them. The design: four inputs and one forecast of when the receipt scan comes. The training: on the university's HiPerGator supercomputer, three copies, each on its own GPU for about an hour and a half, averaged together. The test: a rule written down first, then 776 fresh lab weeks, scored once.
8. **Why a neural network and not something simpler?** [Daniel] We have both. The simpler survival model looks at one specimen at a time. TracerNet also reads the rest of the lab, and on the fair test that was worth about ten more minutes of warning per late specimen. The survival model stays as a baseline a lab scientist can read.
9. **What would version three change?** [Daniel] Three things, each fixed before the next is judged. A calibrated simulator, built so that late specimens come mostly from things going wrong. A fairer alert budget, scaled to each lab's receiving staff, with no alert once under 15 minutes are left. And a network that reads the lab's recent scans and scores every waiting specimen together. It's fully specified, with its own rule written in advance, but training it takes more GPU time than we had.
10. **How often is it right about where the specimen is?** [Daniel] At 30 minutes of silence, the true place is in its top three about 88% of the time and its first guess about 55%, on synthetic data. So an alert says something is off more reliably than it says where.
11. **How many false alarms?** [Daniel] Plenty, by design. At 6 alerts a shift, about half of TracerNet's alerts go to specimens that arrive in time, about three a shift. That's still the fewest per alert of any method we tested.
12. **Why does the clock stop at receipt?** [Karissa] Where a window ends is a clinical call. Receipt in the lab is the standard measure, and it's what the policy table uses. A delay at the bench after receipt is real, but it's outside what Tracer watches.
13. **Is any real patient or hospital data in this?** [Karissa] No. We checked a public 100-patient MIMIC-IV extract and set it aside, because it describes intensive care, not a general lab. No data from any workplace is used anywhere.
14. **Could a lab use it tomorrow?** [Karissa] Not yet. It needs a real lab's scan log to test on, clinical review of the deadlines, and a decision about who answers the alerts. It needs no new hardware, though: only the scans the lab already records.
15. **How did you use AI to build it?** [Daniel] Claude Code, a coding agent, wrote the code and tests under rules I set, and I made the calls the repo couldn't. A small Claude model wrote the first version's scan trails: 11,967 of 12,000 passed a nine-check validator, for about two dollars. For version two, OpenAI models wrote the lab weeks, about seventy-three dollars in all. It's all in the AI teaming log in the repo.
16. **Why did it alert when the risk was only about 2 percent?** [Daniel] The alert line isn't a fixed percentage. It's set so a lab gets about six alerts a shift, and a lung wash counts three times, so for this tube the line sits near 2 percent. Alerting while the risk is still small is what buys the warning time.
17. **Can you trust the reasons it gives?** [Daniel] Partly. We test them by removing the top three reasons and checking that the risk drops more than when we remove three at random. That held in about 69 percent of alerts on our validation weeks, just under the 70 percent we set in advance, so treat the reasons as hints, not proof.

Questions to ask the room if it goes quiet:

- If you were the tech getting these alerts, how many a shift would you answer before you stopped looking?
- Which specimen would you want flagged first: a urine with an hour left, or a spinal fluid with two?

## Where the numbers come from

| Claim | Source in the repo |
|---|---|
| About 62% (61.9%) of errors before analysis in one stat laboratory; spinal fluid handling | `docs/problem-evidence.md` (Carraro and Plebani 2007; Miller et al., IDSA and ASM 2018) |
| Rejection, recollection and chasing specimens | `docs/project-spec.md`, the problem and who is affected |
| 60-minute window for unpreserved urine (IDSA and ASM 2024); 44 policy rows, 10 assumed; windows from 60 minutes to days | `config/breach_policy.yaml`, from Karissa's policy table |
| A public 100-patient MIMIC-IV extract, all intensive care | `docs/mimic-demo-findings.md` |
| Every 5 minutes | `docs/neural/spec.md`, the clock tick |
| The stalled tube, a lung wash (BAL) at room temperature with a 120-minute window (IDSA and ASM 2024): alert at 25 minutes of silence, 95 minutes before its deadline, "Check the tube station"; found and scanned at 68 minutes | `config/breach_policy.yaml` (the window), `visuals/exhibit-3d/src/model/tracernet-stories.json` (TracerNet's stored alert) and `visuals/exhibit-3d/src/model/fates.ts` (the scene's scripted path); the video is `docs/talk/media/stalled-tube.mp4`, recorded from `docs/demo/play/?scene=2` at half speed |
| The first version: 12,000 trails requested, 11,967 accepted, $2.16; nine checks; every specimen drawn on its own | `datasets/manifest.json`, `src/generator/`, `docs/neural/spec.md` §0 |
| Version two: 8,547 lab weeks, eight kinds of hospital (critical access rural to cancer center), four kinds of week (2,860 normal, 2,741 stressed, 1,552 disrupted, 1,394 edge); AI models write each week's configuration and the simulator writes every event and label | `datasets/scenarios-v2.manifest.json`; `docs/neural/spec.md` §4.1 and §5 |
| About seventy-three dollars of OpenAI spend for the lab weeks and the fresh test set | `AGENTS.md` spend record, `data/openai/ledger.sqlite` |
| TracerNet's inputs: the specimen, its silence and window; the lab's count series over 36 five-minute steps (3 hours); up to 16 specimens from the same unit or route collected around the same time; the lab's history fingerprint. Its output: the distribution of the receipt time, including never | `docs/neural/spec.md` §7.1, §7.3 and §7.4 |
| Three copies averaged | `docs/neural/phase2-log.md`, candidate C1, seeds 0 to 2 (`artifacts/tracernet/v2`) |
| Trained on HiPerGator: each copy on one B200 GPU for 95 to 101 minutes, 20 epochs of 20 million samples | `docs/neural/phase2-log.md`, Phase 2 |
| v1, the survival model: a formula written by hand with a few fitted numbers, judging one specimen at a time; 13.6 minutes on the fresh weeks, refit to each lab week | `docs/architecture.md` §5; `results/neural/test_fresh/evaluation.json`, `analytic_local` at 6 per shift and 3-2-1 weights |
| v3, designed and not built: a calibrated simulator, an alert budget scaled to receiving staff with no alert under 15 minutes left, and a network that reads recent scans and scores every waiting specimen together, each change fixed before the next is judged, under its own rule written in advance | `docs/neural/v3-proposal.md` §0, §4, §6 and §10 |
| The replay on slide 8: the stalled tube's risk of missing every 5 minutes from 5 to 65 minutes (0.7% to 28.5%), its alert at 25 minutes, the alert line (1.9% for this tier-1 specimen at 6 alerts a shift and 3-2-1 weights), and its reasons (4 specimens from the emergency department still outstanding; 1 of 1 sent with it arrived) | `docs/demo/neural.json`, specimen `SP-r24-000247` (`p_miss`, `headline.alert_min`, `headline.factors`); the line in `visuals/exhibit-3d/src/model/tracernet-stories.json` |
| 417,369 learned weights in each of TracerNet's three copies | `artifacts/tracernet/v2/model.pt`, counted: 98 tensors, every one learned, none a stored constant; more than the spec's estimate of about 0.31 million, since the search chose 48 temporal channels (`artifacts/tracernet/v2/config.yaml`) |
| Twenty rounds of twenty million guesses for each copy | `docs/neural/phase2-log.md`, Phase 2 |
| The usual survival networks have no "never arrives" outcome; TracerNet's forecast includes never; attention over up to 16 specimens that left with it | `docs/neural/spec.md` §7.1 to §7.3 |
| About a minute and a half less warning without the rest of the lab | `results/neural/REPORT.md` §6, ablation A6: 21.85 minutes with the lab and 20.29 without it on test (22.25 and 20.71 on validation) |
| Built simple first, each part kept only if it earned its place | `docs/neural/spec.md` §7.9; `results/neural/selection.json` (rung C chosen) |
| The reasons' check: the top three beat three random in 68.9% of validation alerts, against 70% | `docs/neural/results-v2.md`, the explanation deletion check |
| The first rule could not separate the methods: every method's median warning was 0, since no method catches half the late specimens at 6 alerts a shift | `results/neural/REPORT.md` §1 |
| TracerNet 23.3 minutes against 13.6 (our survival model, refit to each lab week) and 7.6 (the simple deadline rule) on 776 fresh lab weeks, the average warning per late specimen at 6 alerts per 8-hour shift and 3-2-1 weights, a miss counting as zero and each warning capped at 2 hours; the rule it passed, written down before the fresh weeks existed; scored once | `docs/neural/results-v2.md`, `results/neural/test_fresh/evaluation.json`; the rule in `docs/neural/preregistration-v2.md`; the fresh set in `datasets/scenarios-v2-fresh.manifest.json` |
| Ranked risk better: AUROC at 30 minutes 0.955 against at most 0.914; fewer false alarms per alert: 0.50 against at least 0.59 | `docs/neural/results-v2.md`, G2 and G3 |
| TracerNet at 1 alert a shift: 3.1 minutes of warning | `results/neural/test_fresh/evaluation.json`, `operating_points` at 1 per shift, 3-2-1 weights |
| About half of TracerNet's alerts false, about three a shift (2.9), the fewest per alert; it still misses most late specimens at this budget | `docs/neural/results-v2.md`, G3; `README.md`, TracerNet |
| Top-3 88% and top-1 55% at 30 minutes | `results/location-accuracy.json` |

## Keeping the slides and this file together

`docs/talk/index.html` carries the same speaker notes as this file, word for word, and the same plain-terms lines, and `tests/test_talk.py` fails if they drift apart, if the slide times stop adding up to the run of show's 15:00, if a link on the slides points at a file that isn't there, if a headline runs past eight words or a slide shows more than about 30 words besides its plain-terms line, if the split between the speakers leaves 45 to 55 percent, or if the result chart stops showing exactly 23.3, 13.6 and 7.6. Change the lines here and on the slides in the same commit.

`docs/talk/script.html` is built from this file. After any change here, run `python scripts/build_talk_script.py` and commit the page with it; `tests/test_talk.py` fails if the page and this file differ. The thumbnails in `docs/talk/thumbs/` are the slides at 1920 by 1080, scaled to 640 by 360; after a slide changes, take them again so the script page shows it as it is. `tests/test_talk_browser.py` opens the slides in Chrome at 1920 by 1080, 1440 by 900, 1280 by 800 and a 390 by 844 phone and fails if a slide runs into its footer or off the screen, shrinks its type to fit on the projector, or shows text too small to read from the back of a room, or if the N, S and P keys stop working.

The QR code for Beat Tracer is `docs/talk/qr-beat.png`, for <https://scalinity.github.io/Tracer/demo/?seed=18#beat>. To write it again:

```sh
python -c "from pathlib import Path; from src.api import qr; qr.write(Path('docs/talk/qr-beat.png'), url='https://scalinity.github.io/Tracer/demo/?seed=18#beat')"
```
