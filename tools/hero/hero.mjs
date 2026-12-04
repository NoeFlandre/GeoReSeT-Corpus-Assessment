// The hero image of the dataset card: the whole eval, hand-drawn with rough.js.
//
// Texts (corpus sentences and photo captions) go two ways: a method predicts their
// land classes, and the map at their place gives the true ones; F1 compares the two.
// `heroSvg()` returns a self-contained SVG (the font is embedded); run this file to
// render it to PNG, the format the Hugging Face card shows:
//
//   npm ci && npm run build
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

import rough from "roughjs/bundled/rough.esm.js";

export const WIDTH = 1600;
export const HEIGHT = 620;
const PALETTE = 64;

const INK = "#2b2b2b";
const STROKE = { strokeWidth: 2.5, roughness: 1.2 };
const MUTED = "#6b6b6b";
const FILLS = {
  text: "#7aa7e0",
  photo: "#f2a65a",
  predict: "#b18be0",
  truth: "#7cc48a",
  score: "#f0cf4f",
};

// One shape or label of the drawing. Kept as data so the labels can be listed.
const box = (x, y, w, h, fill) => ({ kind: "box", x, y, w, h, fill });
const card = (x, y, w, h) => ({ kind: "card", x, y, w, h });
const pill = (x, y, w, fill) => ({ kind: "pill", x, y, w, fill });
const arrow = (points) => ({ kind: "arrow", points });
const line = (points) => ({ kind: "line", points });
const dot = (x, y) => ({ kind: "dot", x, y });
const text = (x, y, value, size = 26, options = {}) => ({
  kind: "text",
  x,
  y,
  value,
  size,
  ...options,
});

const SCENE = [
  // Texts: corpus sentences, split by the land-use label, and photo captions.
  box(40, 60, 380, 270, FILLS.text),
  text(230, 108, "corpus sentences", 34, { bold: true }),
  text(230, 148, "Wikipedia · websites · Wikivoyage · OSM", 21),
  text(230, 196, "describes land use? (LFM2.5 · Gemma)", 21, { color: MUTED }),
  pill(72, 222, 88, FILLS.text),
  text(116, 253, "yes"),
  pill(176, 222, 80, FILLS.text),
  text(216, 253, "no"),
  pill(272, 222, 120, FILLS.text),
  text(332, 253, "translated"),
  text(230, 302, "+ English sentences from the same places", 19, {
    color: MUTED,
  }),

  box(40, 380, 380, 170, FILLS.photo),
  text(230, 430, "photo captions", 34, { bold: true }),
  text(230, 472, "geotagged photos, captioned by", 21, { color: MUTED }),
  text(230, 510, "Gemma 4 E4B · LFM3-VL"),

  // Every text goes both ways: to a predictor, and to the map at its place.
  line([
    [425, 195],
    [480, 355],
    [425, 465],
  ]),
  dot(480, 355),
  arrow([
    [480, 355],
    [515, 220],
    [570, 175],
  ]),
  arrow([
    [480, 355],
    [515, 420],
    [570, 455],
  ]),

  // Predicted classes.
  text(760, 52, "predicted classes", 24, { color: MUTED }),
  box(580, 70, 360, 210, FILLS.predict),
  card(605, 92, 310, 76),
  text(760, 128, "LLM", 30, { bold: true }),
  text(760, 156, "Qwen3.5-9B, zero-shot", 20, { color: MUTED }),
  card(605, 184, 310, 76),
  text(760, 220, "k-NN on embeddings", 28, { bold: true }),
  text(760, 248, "neighbours from other regions", 20, { color: MUTED }),

  // True classes.
  text(760, 590, "true classes, from the map at the place", 24, {
    color: MUTED,
  }),
  box(580, 350, 360, 210, FILLS.truth),
  card(605, 372, 310, 76),
  text(760, 408, "EUNIS", 30, { bold: true }),
  text(760, 436, "Europe · 3 habitat levels", 20, { color: MUTED }),
  card(605, 464, 310, 76),
  text(760, 500, "WorldCover", 30, { bold: true }),
  text(760, 528, "world · 11 land-cover classes", 20, { color: MUTED }),

  // The comparison, and the slices it is reported on.
  arrow([
    [950, 175],
    [1040, 200],
    [1110, 270],
  ]),
  arrow([
    [950, 455],
    [1040, 430],
    [1110, 360],
  ]),
  box(1120, 130, 440, 360, FILLS.score),
  text(1340, 198, "F1 + 95% CI", 46, { bold: true }),
  text(1340, 240, "micro · macro, against a baseline", 21, { color: MUTED }),
  pill(1150, 280, 180, FILLS.score),
  text(1240, 311, "per source"),
  pill(1350, 280, 180, FILLS.score),
  text(1440, 311, "per place"),
  pill(1150, 346, 180, FILLS.score),
  text(1240, 377, "yes vs no"),
  pill(1350, 346, 180, FILLS.score),
  text(1440, 377, "per language"),
  pill(1150, 412, 380, FILLS.score),
  text(1340, 443, "translated vs English"),
];

/** Every label of the drawing, in drawing order. */
export const LABELS = SCENE.filter((item) => item.kind === "text").map(
  (item) => item.value,
);

/** Return the drawing as an SVG document; ``seed`` fixes the hand-drawn strokes. */
export function heroSvg(seed = 7) {
  const generator = rough.generator({ options: { seed, stroke: INK } });
  const body = SCENE.map((item) => draw(generator, item)).join("\n");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${WIDTH} ${HEIGHT}" width="${WIDTH}" height="${HEIGHT}">
<style>${fontFace()}text{font-family:"Patrick Hand",cursive;text-anchor:middle;fill:${INK}}</style>
<rect width="${WIDTH}" height="${HEIGHT}" fill="#ffffff"/>
${body}
</svg>
`;
}

function draw(generator, item) {
  switch (item.kind) {
    case "box":
      return paths(
        generator,
        generator.rectangle(item.x, item.y, item.w, item.h, {
          fill: item.fill,
          fillStyle: "hachure",
          hachureGap: 11,
          fillWeight: 1.2,
          strokeWidth: 2,
          roughness: 1.4,
        }),
      );
    case "card":
      return paths(
        generator,
        generator.rectangle(item.x, item.y, item.w, item.h, {
          fill: "#ffffff",
          fillStyle: "solid",
          strokeWidth: 2,
          roughness: 1.4,
        }),
      );
    case "pill":
      return paths(
        generator,
        generator.rectangle(item.x, item.y, item.w, 44, {
          fill: "#ffffff",
          fillStyle: "solid",
          stroke: item.fill,
          strokeWidth: 2.5,
          roughness: 1.1,
        }),
      );
    case "arrow":
      return arrowPaths(generator, item.points);
    case "dot":
      return paths(
        generator,
        generator.circle(item.x, item.y, 14, {
          fill: INK,
          fillStyle: "solid",
          roughness: 0.8,
        }),
      );
    case "line":
      return paths(generator, generator.linearPath(item.points, STROKE));
    default:
      return label(item);
  }
}

function paths(generator, drawable) {
  return generator
    .toPaths(drawable)
    .map(
      (path) =>
        `<path d="${path.d}" stroke="${path.stroke}" stroke-width="${path.strokeWidth}" fill="${path.fill ?? "none"}"/>`,
    )
    .join("");
}

// A curved shaft through ``points`` and a two-stroke head on the last one.
function arrowPaths(generator, points) {
  const options = STROKE;
  const [tipX, tipY] = points.at(-1);
  const [fromX, fromY] = points.at(-2);
  const angle = Math.atan2(tipY - fromY, tipX - fromX);
  const barb = (turn) => [
    tipX - 18 * Math.cos(angle + turn),
    tipY - 18 * Math.sin(angle + turn),
  ];
  return [
    generator.curve(points, options),
    generator.linearPath([barb(0.45), [tipX, tipY], barb(-0.45)], options),
  ]
    .map((drawable) => paths(generator, drawable))
    .join("");
}

function label({ x, y, value, size, bold = false, color = INK }) {
  const weight = bold ? ' font-weight="700"' : "";
  const safe = value.replaceAll("&", "&amp;").replaceAll("<", "&lt;");
  return `<text x="${x}" y="${y}" font-size="${size}" fill="${color}"${weight}>${safe}</text>`;
}

// Patrick Hand (SIL Open Font License), embedded so the SVG renders the same
// anywhere. Its "1" does not read as "l", which matters for F1.
function fontFace() {
  const file = createRequire(import.meta.url).resolve(
    "@fontsource/patrick-hand/files/patrick-hand-latin-400-normal.woff2",
  );
  const data = readFileSync(file).toString("base64");
  return `@font-face{font-family:"Patrick Hand";src:url(data:font/woff2;base64,${data}) format("woff2")}`;
}

/** Render the drawing to ``output``: a PNG at twice the size, for sharp screens,
 * cut to 64 colours, which keeps the look at a quarter of the bytes. */
async function render(output) {
  const { chromium } = await import("playwright");
  const { default: UPNG } = await import("upng-js");
  const browser = await chromium.launch();
  const page = await browser.newPage({
    viewport: { width: WIDTH, height: HEIGHT },
    deviceScaleFactor: 2,
  });
  await page.setContent(`<body style="margin:0">${heroSvg()}</body>`);
  await page.evaluate(() => document.fonts.ready);
  const image = UPNG.decode(await page.locator("svg").screenshot());
  await browser.close();
  const rgba = UPNG.toRGBA8(image);
  writeFileSync(
    output,
    Buffer.from(UPNG.encode(rgba, image.width, image.height, PALETTE)),
  );
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  await render(process.argv[2] ?? "pipeline.png");
}
