"""The talk's slides on a real screen (docs/talk/).

Loads the deck in headless Chrome at a 1920 by 1080 shared screen, 1440 by 900 and 1280 by 800 laptops and a 390 by 844 phone. On
every slide nothing runs into the footer or off the screen, the caveat and the progress rail do not overlap, the
projected type is not shrunk to fit, nothing projected is too small to read from the back of a room, and the
slides that show the demo or its numbers say on screen that the data is synthetic. Then it presses
the keys the presenter uses (N, S, P and the arrows), opens the script page from the presenter window and checks
that the three share one talk clock, and opens the script page on one speaker's lines at phone width.
Needs node, Playwright (from visuals/exhibit-3d/node_modules) and Google Chrome, and is skipped without them, unless
TRACER_REQUIRE_BROWSER=1 is set, when a missing one fails the run instead (use it before a talk or a push).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DECK = (ROOT / "docs" / "talk" / "index.html").read_text(encoding="utf-8")
NODE = shutil.which("node")
SYNTHETIC = set(range(4, 15))  # the slides that show the demo or its numbers
LENGTH = "15:00"  # the talk's length, where its last beat ends
SLIDES = 15
PROJECTED = {1920, 1280}  # the widths where the type must not shrink
SMALLEST_PX = 24  # the shortest line of text allowed on the 1280 by 800 screen


def playwright_dir() -> Path | None:
    """Playwright from the 3D exhibit's node_modules, here or, from a git worktree, in the main checkout."""
    candidates = [ROOT / "visuals" / "exhibit-3d" / "node_modules" / "playwright"]
    try:
        common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
        if common:
            candidates.append(Path(common).parent / "visuals" / "exhibit-3d" / "node_modules" / "playwright")
    except (OSError, subprocess.SubprocessError):
        pass
    return next((c for c in candidates if (c / "package.json").exists()), None)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


BROWSER_CHECK = """
const { chromium } = require(PLAYWRIGHT);
(async () => {
  let browser;
  try { browser = await chromium.launch({ channel: "chrome", headless: true }); }
  catch (e) { console.log(JSON.stringify({ skip: "Google Chrome did not start: " + String(e.message).split("\\n")[0] })); return; }
  const out = { sizes: [], keys: {}, script: {} };
  const until = async (p, fn, ms) => { try { await p.waitForFunction(fn, null, { timeout: ms || 5000 }); return true; } catch (e) { return false; } };
  const watch = (page, list) => {
    page.on("pageerror", (e) => list.push(String(e)));
    page.on("console", (m) => { if (m.type() === "error") list.push(m.text()); });
  };

  for (const [width, height] of [[1920, 1080], [1440, 900], [1280, 800], [390, 844]]) {
    const ctx = await browser.newContext({ viewport: { width, height }, reducedMotion: "reduce" });
    const page = await ctx.newPage();
    const errors = [];
    watch(page, errors);
    await page.goto(BASE + "/talk/index.html#0", { waitUntil: "load" });
    const slides = [], count = await page.evaluate(() => document.querySelectorAll(".slide").length);
    for (let i = 0; i < count; i++) {
      await page.evaluate((n) => { location.hash = "#" + n; }, i);
      await page.waitForFunction((n) => document.querySelectorAll(".slide")[n].classList.contains("on"), i);
      await page.evaluate(() => Promise.all(document.getAnimations().map((a) => a.finished.catch(() => {}))));
      slides.push(await page.evaluate(() => {
        const s = document.querySelector(".slide.on");
        const natural = document.getElementById("unit").getBoundingClientRect().width / 100;
        const set = s.style.getPropertyValue("--u");
        const content = [...s.children].filter((c) => !c.matches(".foot, .notes-src"));
        const foot = s.querySelector(".foot");
        let smallest = Infinity;
        const walker = document.createTreeWalker(s, NodeFilter.SHOW_TEXT);
        while (walker.nextNode()) {
          const node = walker.currentNode, parent = node.parentElement;
          if (!node.textContent.trim() || parent.closest(".notes-src")) continue;
          if (parent instanceof SVGElement) { smallest = Math.min(smallest, parent.getBoundingClientRect().height); continue; }
          const range = document.createRange();
          range.selectNodeContents(node);
          for (const r of range.getClientRects()) if (r.height > 0) smallest = Math.min(smallest, r.height);
        }
        const caveat = [...s.querySelectorAll(".caveat")].find((c) => c.textContent.trim() === "Synthetic data, no clinical review.");
        const cr = caveat ? caveat.getBoundingClientRect() : null;
        const rr = document.querySelector(".rail").getBoundingClientRect();
        const fr = foot ? foot.getBoundingClientRect() : null;
        return {
          shrink: set ? parseFloat(set) / natural : 1,
          contentBottom: Math.max(...content.map((c) => c.getBoundingClientRect().bottom)),
          contentRight: Math.max(...content.map((c) => c.getBoundingClientRect().right)),
          railTop: rr.top,
          footMeetsRail: !!fr && fr.left < rr.right && rr.left < fr.right && fr.top < rr.bottom && rr.top < fr.bottom,
          footTop: foot ? foot.getBoundingClientRect().top : null,
          smallest,
          caveatOnScreen: !!cr && cr.width > 0 && cr.top >= 0 && cr.bottom <= innerHeight && cr.right <= innerWidth
            && getComputedStyle(s).visibility === "visible",
        };
      }));
    }
    out.sizes.push({ width, height, slides, errors });
    await ctx.close();
  }

  // R plays the slide on show again from its start: the title's run-of-show strip, drawn by 3 s, draws again.
  {
    const rctx = await browser.newContext({ viewport: { width: 1280, height: 800 } });
    const rp = await rctx.newPage();
    const r = out.replay = { errors: [] };
    watch(rp, r.errors);
    await rp.goto(BASE + "/talk/index.html#0", { waitUntil: "load" });
    await rp.waitForTimeout(3600);
    const at = () => rp.evaluate(() => { const a = document.querySelector(".slide.on .show").getAnimations()[0]; return a ? Math.round(a.currentTime) : null; });
    r.before = await at();
    await rp.keyboard.press("r");
    r.after = await at();
    await rctx.close();
  }

  // The presenter's keys, on a laptop whose system setting is light: the deck still opens dark.
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 }, colorScheme: "light", reducedMotion: "reduce" });
  const page = await ctx.newPage();
  const errors = [];
  watch(page, errors);
  await page.goto(BASE + "/talk/index.html#0", { waitUntil: "load" });
  const k = out.keys;
  k.themeButtonCount = await page.locator("#b-theme").count();
  k.themeAtLoad = await page.evaluate(() => document.documentElement.getAttribute("data-theme"));
  await page.keyboard.press("l");
  k.themeAfterL = await page.evaluate(() => document.documentElement.getAttribute("data-theme"));
  await page.keyboard.press("l");
  k.themeAfterLL = await page.evaluate(() => document.documentElement.getAttribute("data-theme"));
  await page.keyboard.press("n");
  k.notesOn = await page.evaluate(() => document.body.classList.contains("shownotes") && document.getElementById("notes").offsetHeight > 0);
  await page.keyboard.press("n");
  k.notesOff = await page.evaluate(() => !document.body.classList.contains("shownotes"));
  await page.keyboard.press("s");
  k.clock = await page.evaluate(() => document.getElementById("nhead").textContent);
  const [popup] = await Promise.all([page.waitForEvent("popup"), page.keyboard.press("p")]);
  watch(popup, errors);
  await popup.waitForLoadState("load");
  await popup.waitForFunction(() => document.body.classList.contains("presenter") && document.querySelector("#nhead .clk b"));
  k.popupUrl = popup.url();
  k.popupFirstLine = await popup.evaluate(() => (document.querySelector("#nbody p:not(.who)") || {}).textContent || "");
  k.popupClock = await popup.evaluate(() => document.getElementById("nhead").textContent);
  k.scriptLink = await popup.evaluate(() => {
    const a = document.querySelector(".pnav a[href='script.html']");
    return a ? { target: a.target, shown: a.getBoundingClientRect().width > 0 } : null;
  });
  await page.keyboard.press("ArrowRight");
  await popup.waitForFunction(() => location.hash === "#1", null, { timeout: 5000 });
  k.popupBeat = await popup.evaluate(() => document.querySelector("#nhead .beat").textContent);
  k.popupSpeakerBlocks = await popup.evaluate(() => [...document.querySelectorAll("#nbody .say")].map((b) => b.getAttribute("data-who")));
  const [script] = await Promise.all([popup.waitForEvent("popup"), popup.click(".pnav a[href='script.html']")]);
  watch(script, errors);
  await script.waitForLoadState("load");
  k.scriptTitle = await script.title();
  // One clock: the script page opens on the clock S started, its Pause and Reset reach the slides and the
  // presenter window, and S on the slides reaches it.
  const link = k.clockLink = {};
  link.scriptOpensRunning = await until(script, () => document.getElementById("b-start").textContent === "Pause");
  await script.click("#b-start");
  link.pauseReachesSlides = await until(page, () => /paused/.test(document.getElementById("nhead").textContent));
  link.pauseReachesPresenter = await until(popup, () => /paused/.test(document.getElementById("nhead").textContent));
  link.slidesStayOnTheirSlide = await page.evaluate(() => location.hash === "#1");
  await script.click("#b-reset");
  link.resetReachesSlides = await until(page, () => /Clock not started/.test(document.getElementById("nhead").textContent));
  await page.keyboard.press("s");
  link.slidesStartReachesScript = await until(script, () => document.getElementById("b-start").textContent === "Pause");
  k.mainStillOnDeck = page.url().includes("/talk/index.html");
  k.errors = errors;
  await ctx.close();

  // On stage, on a laptop whose system setting is light: the video, the live game and the presenter window.
  const mctx = await browser.newContext({ viewport: { width: 1920, height: 1080 }, colorScheme: "light" });
  const m = await mctx.newPage();
  const md = out.media = {};
  const merrors = out.mediaErrors = [];
  watch(m, merrors);
  const clip = () => document.querySelector("video.clip");
  await m.goto(BASE + "/talk/index.html#3", { waitUntil: "load" });
  md.wholeVideoInMemory = await until(m, () => document.querySelector("video.clip").src.startsWith("blob:"), 15000);
  await m.keyboard.press("ArrowRight");
  md.plays = await until(m, () => !document.querySelector("video.clip").paused && document.querySelector("video.clip").currentTime > 0.2);
  await m.keyboard.press("ArrowRight");
  md.pausesOnLeave = await m.evaluate(() => document.querySelector("video.clip").paused);
  await m.keyboard.press("ArrowLeft");
  md.rewindsOnReturn = await m.evaluate(() => document.querySelector("video.clip").currentTime < 1);
  await m.keyboard.press("ArrowRight");
  md.gameReady = await until(m, () => !!document.querySelector("iframe.game.ready"), 15000);
  const frame = m.frames().find((f) => f.url().includes("/demo/"));
  md.gameDark = !!frame && await frame.evaluate(() => {
    const [r, g, b] = getComputedStyle(document.body).backgroundColor.match(/\\d+/g).map(Number);
    return r + g + b < 150;
  });
  md.noWayOutOfTheGame = !!frame && await frame.evaluate(() => {
    const play = document.body.classList.contains("play");
    document.body.classList.add("play");
    const a = document.createElement("a");
    a.className = "bt-back";
    document.body.appendChild(a);
    const hidden = getComputedStyle(a).display === "none";
    a.remove();
    if (!play) document.body.classList.remove("play");
    return hidden;
  });
  if (frame) await frame.click("#game-go");
  await m.keyboard.press("ArrowRight");
  md.arrowLeavesTheGame = await until(m, () => location.hash === "#6");
  await m.keyboard.press("ArrowLeft");
  await m.mouse.click(60, 540);
  await m.waitForTimeout(300);
  md.aClickStaysOnTheGame = await m.evaluate(() => location.hash === "#5");
  await m.keyboard.press("ArrowRight");
  await until(m, () => location.hash === "#6");
  // The game focuses a card at the start of each round, even with its slide gone; focus has to come back.
  if (frame) await frame.evaluate(() => { const b = document.createElement("button"); b.textContent = "card"; document.body.appendChild(b); b.focus(); });
  md.focusStaysOnTheDeck = await m.evaluate(() => document.activeElement !== document.querySelector("iframe.game"));
  await m.keyboard.press("9");
  md.digitsWorkAfterTheGame = await until(m, () => location.hash === "#9");
  await m.emulateMedia({ media: "print" });
  md.printShowsTheGamesPicture = await m.evaluate(() => getComputedStyle(document.querySelector(".shot")).visibility === "visible");
  await m.emulateMedia({ media: "screen" });
  // With the network gone, the video still plays to its end.
  await mctx.setOffline(true);
  await m.keyboard.press("4");
  await m.evaluate(() => { document.querySelector("video.clip").playbackRate = 16; });
  md.playsThroughOffline = await until(m, () => document.querySelector("video.clip").ended || document.querySelector("video.clip").currentTime > 55, 15000);
  await mctx.setOffline(false);
  // In full screen nothing but the slide can appear: no notes (N), no presenter window (P), no controls.
  await m.keyboard.press("f");
  md.fullScreen = await until(m, () => !!document.fullscreenElement);
  await m.mouse.move(400, 300);
  await m.mouse.move(420, 320);
  await m.keyboard.press("n");
  let opened = false;
  m.once("popup", () => { opened = true; });
  await m.keyboard.press("p");
  await m.waitForTimeout(600);
  md.fullScreenShowsOnlyTheSlide = !opened && await m.evaluate(() =>
    getComputedStyle(document.getElementById("notes")).display === "none"
    && getComputedStyle(document.querySelector(".chrome")).display === "none");
  await m.keyboard.press("f");
  md.fullScreenEnds = await until(m, () => !document.fullscreenElement);
  // Home puts a game played during the warm-up back to its first round.
  await m.keyboard.press("Home");
  md.homeResetsTheGame = false;
  for (let t = 0; t < 40 && !md.homeResetsTheGame; t++) {
    await m.waitForTimeout(250);
    md.homeResetsTheGame = await frame.evaluate(() => !!window.TracerDemo && window.TracerDemo.game().phase === "ready"
      && window.TracerDemo.game().seed === 1).catch(() => false);
  }
  const pres = await mctx.newPage();
  watch(pres, merrors);
  await pres.goto(BASE + "/talk/index.html?presenter#4", { waitUntil: "load" });
  await pres.waitForTimeout(500);
  md.presenterPlaysNothing = await pres.evaluate(() => document.querySelector("video.clip").paused
    && !document.querySelector("iframe.game").hasAttribute("src") && !document.querySelector("video.clip").src.startsWith("blob:"));
  await mctx.close();

  // The channel on its own, in a context of its own: a probe page listens on the old channel and plays a
  // stranger on the new one.
  const qctx = await browser.newContext({ viewport: { width: 1280, height: 800 }, reducedMotion: "reduce" });
  const deck = await qctx.newPage(), reader = await qctx.newPage(), probe = await qctx.newPage();
  const q = out.protocol = { errors: [] };
  watch(deck, q.errors);
  watch(reader, q.errors);
  await probe.goto(BASE + "/talk/qr-beat.png");
  await probe.evaluate(() => {
    window.old = [];
    window.replies = [];
    new BroadcastChannel("tracer-talk").onmessage = (m) => window.old.push(m.data);
    window.ch = new BroadcastChannel("tracer-talk-2");
    window.ch.onmessage = (m) => window.replies.push(m.data);
  });
  await deck.goto(BASE + "/talk/index.html#3", { waitUntil: "load" });
  await reader.goto(BASE + "/talk/script.html", { waitUntil: "load" });
  const state = async () => ({
    hash: await deck.evaluate(() => location.hash),
    deckClock: await deck.evaluate(() => document.getElementById("p-clock").textContent),
    scriptClock: await reader.evaluate(() => document.getElementById("b-start").textContent),
  });
  const askDeck = async () => {
    await probe.evaluate(() => { window.replies = []; window.ch.postMessage({ ask: true }); });
    await probe.waitForFunction(() => window.replies.some((r) => r && typeof r.i === "number"));
    return probe.evaluate(() => window.replies.filter((r) => r && typeof r.i === "number").map((r) => "clock" in r));
  };
  // A window that has just opened answers with its slide but not its blank clock.
  q.freshReplyHasClock = await askDeck();
  q.before = await state();
  // Malformed messages change nothing and throw nothing; the ask after them returns once the deck has read them all.
  await probe.evaluate(() => {
    for (const msg of [{ i: 0.5 }, { i: NaN }, { i: 99 }, { i: -1 }, { i: "2" }, { clock: { acc: 1n, since: null } },
      { clock: { acc: "5", since: null } }, { clock: { acc: -5, since: null } }, { clock: { acc: Infinity, since: null } },
      { clock: { acc: 0, since: "now" } }, { clock: { acc: 0 } }, { clock: null }, "text", 7, null]) window.ch.postMessage(msg);
  });
  await askDeck();
  q.afterMalformed = await state();
  // A well-formed clock after them still reaches both pages.
  await probe.evaluate(() => window.ch.postMessage({ clock: { acc: 0, since: Date.now() } }));
  q.validAccepted = await until(reader, () => document.getElementById("b-start").textContent === "Pause")
    && await until(deck, () => document.getElementById("p-clock").textContent === "Reset the clock");
  // S, Pause and Reset never reach the old channel, where pages from before the shared clock listen.
  await deck.keyboard.press("s");
  await reader.click("#b-start");
  await reader.click("#b-reset");
  await askDeck();
  q.oldChannel = await probe.evaluate(() => window.old.length);
  await qctx.close();

  // The script page opened on Karissa's lines: hers in full, Daniel's down to one cue each.
  const sctx = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
  const sp = await sctx.newPage();
  const serrors = [];
  watch(sp, serrors);
  await sp.goto(BASE + "/talk/script.html?who=karissa", { waitUntil: "load" });
  out.script = await sp.evaluate(() => {
    const shown = (e) => e.getClientRects().length > 0;
    const of = (sel) => [...document.querySelectorAll(sel)];
    return {
      sections: of("section[data-slide]").length,
      karissaLines: of('.block[data-who="Karissa"] .line').length,
      karissaLinesShown: of('.block[data-who="Karissa"] .line').filter(shown).length,
      danielLinesShown: of('.block[data-who="Daniel"] .line').filter(shown).length,
      danielBlocks: of('.block[data-who="Daniel"]').length,
      danielCuesShown: of('.block[data-who="Daniel"] .cue').filter(shown).length,
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      followStartsOff: document.getElementById("b-follow").getAttribute("aria-pressed") === "false",
      setupHidden: !shown(document.getElementById("before")),
    };
  });
  out.script.errors = serrors;
  await sctx.close();
  await browser.close();
  console.log(JSON.stringify(out));
})();
"""


def missing(why: str):
    """Skip without a browser, or fail when TRACER_REQUIRE_BROWSER=1 says the run must see one."""
    (pytest.fail if os.environ.get("TRACER_REQUIRE_BROWSER") == "1" else pytest.skip)(why)


@pytest.fixture(scope="module")
def browser_result(tmp_path_factory):
    if NODE is None:
        missing("node is not installed")
    playwright = playwright_dir()
    if playwright is None:
        missing("Playwright is not installed in visuals/exhibit-3d/node_modules")
    tmp = tmp_path_factory.mktemp("talk")
    port = free_port()
    server = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", str(ROOT / "docs")],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            with socket.socket() as sock:
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.05)
        script = tmp / "check.js"
        script.write_text(f"const PLAYWRIGHT = {json.dumps(str(playwright))}, BASE = {json.dumps(f'http://127.0.0.1:{port}')};\n"
                          + BROWSER_CHECK, encoding="utf-8")
        done = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=120)
    finally:
        server.terminate()
        server.wait(timeout=10)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    if "skip" in result:
        missing(result["skip"])
    return result


def test_every_slide_fits_and_reads_from_the_back_of_the_room(browser_result):
    for size in browser_result["sizes"]:
        assert size["errors"] == [], size["errors"]
        assert len(size["slides"]) == SLIDES, "every slide is measured"
        for i, s in enumerate(size["slides"]):
            where = f"slide {i} at {size['width']} by {size['height']}"
            if size["width"] in PROJECTED:
                assert s["shrink"] >= 0.9, (where, "the type was shrunk to fit", s)
            assert not s["footMeetsRail"], (where, "the caveat and the progress rail overlap", s)
            assert s["contentBottom"] <= s["railTop"] - 4, (where, "the content runs into the footer", s)
            if s["footTop"] is not None:
                assert s["contentBottom"] <= s["footTop"] - 4, (where, "the content runs into the caveat", s)
            assert s["contentRight"] <= size["width"], (where, "the content runs off the right edge", s)
            if size["width"] == 1280:
                assert s["smallest"] >= SMALLEST_PX, (where, "a line of text is too small to read projected", s)
            if i in SYNTHETIC:
                assert s["caveatOnScreen"], (where, "the synthetic-data caveat is not on screen")


def test_r_replays_the_slide_on_show(browser_result):
    r = browser_result["replay"]
    assert r["errors"] == [], r["errors"]
    assert r["before"] is not None and r["before"] >= 2900, ("the title's strip had finished drawing", r)
    assert r["after"] is not None and r["after"] < 500, ("R drew it again from its start", r)


def test_the_presenter_keys_work(browser_result):
    k = browser_result["keys"]
    assert k["errors"] == [], k["errors"]
    assert k["themeAtLoad"] == "dark", "the deck must open dark even when the system setting is light"
    assert k["themeButtonCount"] == 0, "the deck has no theme switch"
    assert (k["themeAfterL"], k["themeAfterLL"]) == ("dark", "dark"), "the deck stays dark"
    assert k["notesOn"] and k["notesOff"], "N must show and hide the notes"
    assert f"of {LENGTH}" in k["clock"], "S must start the talk clock"
    assert "?presenter" in k["popupUrl"], "P must open the presenter window"
    first_note = re.search(r'<aside class="notes-src"><p>(.*?)</p>', DECK).group(1)
    assert k["popupFirstLine"] == first_note
    assert f"of {LENGTH}" in k["popupClock"], "the presenter window takes the clock from the slides"
    assert k["popupBeat"] == "1. A specimen goes silent", "the presenter window follows the slides"
    assert k["popupSpeakerBlocks"] == ["Karissa"]
    assert k["scriptLink"] == {"target": "_blank", "shown": True}
    assert k["scriptTitle"] == "Tracer talk script" and k["mainStillOnDeck"]
    assert k["clockLink"] == {"scriptOpensRunning": True, "pauseReachesSlides": True, "pauseReachesPresenter": True,
                              "slidesStayOnTheirSlide": True, "resetReachesSlides": True, "slidesStartReachesScript": True}, \
        "the slides, the presenter window and the script page must share one clock"


def test_the_video_and_the_game_behave_on_stage(browser_result):
    assert browser_result["mediaErrors"] == [], browser_result["mediaErrors"]
    failed = [name for name, ok in browser_result["media"].items() if ok is not True]
    assert len(browser_result["media"]) == 18 and not failed, failed


def test_the_script_page_opens_on_one_speakers_lines(browser_result):
    s = browser_result["script"]
    assert s["errors"] == [], s["errors"]
    assert s["sections"] == SLIDES
    assert s["karissaLines"] > 0 and s["karissaLinesShown"] == s["karissaLines"], s
    assert s["danielLinesShown"] == 0 and s["danielCuesShown"] == s["danielBlocks"] > 0, s
    assert s["overflow"] <= 0, "the script page scrolls sideways on a phone"
    assert s["followStartsOff"], "the clock must not scroll a reader away from their line unless asked"
    assert s["setupHidden"], "Karissa's view of the script must not show the setup commands"



def test_the_shared_clock_ignores_old_pages_bad_messages_and_blank_clocks(browser_result):
    q = browser_result["protocol"]
    assert q["errors"] == [], q["errors"]
    assert q["freshReplyHasClock"] == [False], "a window that has just opened must not send its blank clock"
    assert q["afterMalformed"] == q["before"], ("a malformed message changed a window", q)
    assert q["validAccepted"], "a well-formed clock must still reach the slides and the script page"
    assert q["oldChannel"] == 0, "the pages must not write to the old channel, where older pages would crash"
