// Tests for the hero diagram: run with `npm test`.
import assert from "node:assert/strict";
import { test } from "node:test";

import { HEIGHT, LABELS, WIDTH, heroSvg } from "./hero.mjs";

test("the drawing is the same on every run", () => {
  assert.equal(heroSvg(), heroSvg());
});

test("another seed gives other strokes", () => {
  assert.notEqual(heroSvg(1), heroSvg(2));
});

test("the canvas has the stated size", () => {
  assert.match(heroSvg(), new RegExp(`viewBox="0 0 ${WIDTH} ${HEIGHT}"`));
});

test("every label is written once", () => {
  const svg = heroSvg();
  for (const label of LABELS) {
    const escaped = label.replaceAll("&", "&amp;");
    assert.equal(svg.split(`>${escaped}<`).length - 1, 1, label);
  }
});

test("the eval names its inputs, methods, maps and scores", () => {
  for (const label of [
    "yes",
    "no",
    "translated",
    "Gemma 4 E4B · LFM3-VL",
    "EUNIS",
    "WorldCover",
    "k-NN on embeddings",
    "F1 + 95% CI",
  ]) {
    assert.ok(LABELS.includes(label), label);
  }
});

test("the font travels inside the file", () => {
  assert.match(
    heroSvg(),
    /@font-face\{font-family:"Patrick Hand";[^}]*base64,/,
  );
});
