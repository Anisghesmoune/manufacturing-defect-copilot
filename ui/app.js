"use strict";

const $ = (id) => document.getElementById(id);

/** Crée un élément. Le texte passe toujours par textContent : rien n'est interprété comme du HTML. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "on") for (const [type, handler] of Object.entries(value)) node.addEventListener(type, handler);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

// La langue vient de `report_language` : le serveur l'écrit dans la page. Chaque texte garde ses deux versions côte à côte.
const ENGLISH = document.documentElement.lang === "en";
const LOCALE = ENGLISH ? "en-GB" : "fr-FR";
const tr = (french, english) => (ENGLISH ? english : french);

const URGENCY = tr(
  { low: "Basse", medium: "Moyenne", high: "Haute", critical: "Critique" },
  { low: "Low", medium: "Medium", high: "High", critical: "Critical" },
);
const SUBSYSTEM = tr({
  aoi_inspection: "Inspection optique", etching_line: "Ligne de gravure", cnc_drilling: "Perçage CNC",
  solder_mask: "Vernis épargne", reflow_oven: "Four de refusion", general_pcb_line: "Ligne générale",
}, {
  aoi_inspection: "Optical inspection", etching_line: "Etching line", cnc_drilling: "CNC drilling",
  solder_mask: "Solder mask", reflow_oven: "Reflow oven", general_pcb_line: "General line",
});
const FAILURE = tr({
  missing_hole_drilling: "Trou manquant au perçage", copper_etching_defect: "Défaut de gravure du cuivre",
  short_circuit: "Court-circuit", open_circuit: "Circuit ouvert", thermal_reflow_fault: "Défaut thermique de refusion",
  solder_mask_or_optical_fault: "Défaut de vernis ou optique", no_fault_routine: "Aucune panne, routine",
}, {
  missing_hole_drilling: "Missing drilled hole", copper_etching_defect: "Copper etching defect",
  short_circuit: "Short circuit", open_circuit: "Open circuit", thermal_reflow_fault: "Reflow temperature fault",
  solder_mask_or_optical_fault: "Solder mask or optical fault", no_fault_routine: "No fault, routine",
});
const DEFECT = tr({
  short: "Court-circuit", open_circuit: "Circuit ouvert", missing_pad: "Pastille absente", missing_hole: "Trou manquant",
  mouse_bite: "Morsure de souris", spur: "Éperon", spurious_copper: "Cuivre parasite", normal_ok: "Conforme (Sans défaut)",
}, {
  short: "Short circuit", open_circuit: "Open circuit", missing_pad: "Missing pad", missing_hole: "Missing hole",
  mouse_bite: "Mouse bite", spur: "Spur", spurious_copper: "Spurious copper", normal_ok: "No defect",
});
const SEVERITY = tr({ fatal: "Grave, la carte peut ne pas marcher", potential: "Moins grave, risque à l'usage" }, { fatal: "Serious, the board may not work", potential: "Less serious, risk in use" });
const BRICK = tr({ vision: "image", nlp: "ticket", rag: "procédures", llm: "rédaction" }, { vision: "image", nlp: "ticket", rag: "procedures", llm: "writing" });
const DECISION = tr({ validated: "Rapport validé", corrected: "Rapport corrigé", rejected: "Rapport rejeté" }, { validated: "Report approved", corrected: "Report corrected", rejected: "Report rejected" });
const NODES = ["vision", "nlp", "rag", "report", "review"];
const MIN_STEP_MS = 900; // laisse le temps de lire chaque étape ; les durées affichées restent les vraies
const BOARD_VIEW_MS = 3000; // une carte entière et ses zones demandent plus de temps

let bricks = {};
let imageFile = null;
let previewUrl = null;
let current = null;
let sampleChoice = 0;

// Sous ce niveau, la réponse du ticket est marquée « à confirmer ». Panne et urgence : comme nlp.confirm_below dans configs/config.yaml.
const UNSURE = { failure_mode: 0.7, urgency: 0.7, subsystem: 0.6 };

/** Nom du défaut dans la langue de l'écran. Le serveur envoie sa classe et son nom français. */
const nameOf = (found) => DEFECT[found.defect_class] ?? found.defect_label_fr;

/** Une décimale, sans jamais arrondir à 100 % une confiance qui n'y est pas. */
const percent = (value) => {
  const shown = value >= 1 ? 100 : Math.min(Math.round(value * 1000) / 10, 99.9);
  return `${shown.toLocaleString(LOCALE, { maximumFractionDigits: 1 })}${tr(" ", "")}%`;
};
const seconds = (ms) => (ms < 1000 ? `${Math.max(1, Math.round(ms))} ms` : `${(ms / 1000).toLocaleString(LOCALE, { maximumFractionDigits: 1 })} s`);
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : tr(`Le serveur a répondu ${response.status}.`, `The server answered ${response.status}.`));
  }
  return response;
}

/* ---------- État des briques ---------- */

function setBricks(list) {
  bricks = Object.fromEntries(list.map((b) => [b.name, b]));
  const simulated = list.filter((b) => b.simulated).map((b) => BRICK[b.name]);
  const mode = $("mode");
  mode.classList.toggle("simulated", simulated.length > 0);
  mode.textContent = simulated.length ? `${tr("Briques simulées : ", "Simulated: ")}${simulated.join(", ")}` : tr("Tous les modèles tournent sur cette machine", "All models run on this computer");
}

function origin(name, ms) {
  const brick = bricks[name];
  const line = el("p", { class: "origin" });
  if (brick?.simulated) line.append(el("span", { class: "sim" }, tr("Simulé", "Simulated")));
  const parts = [brick?.detail, ms === undefined ? null : seconds(ms)].filter(Boolean);
  line.append(parts.join(", "));
  return line;
}

/* ---------- Chaîne ---------- */

function setNode(name, state, ...content) {
  const node = $(`node-${name}`);
  node.className = `node ${state}`;
  node.querySelector(".body").replaceChildren(...content.filter(Boolean));
  return node;
}

function resetChain() {
  const idle = {
    vision: tr("Le défaut vu sur la photo", "The defect seen in the photo"), nlp: tr("L'urgence, la ligne et la panne décrites", "The urgency, line and fault described"),
    rag: tr("Les étapes de SOP qui s'appliquent", "The SOP steps that apply"), report: tr("La cause, les actions et la sécurité, avec leurs sources", "The cause, actions and safety, with their sources"),
    review: tr("Une personne valide, corrige ou rejette", "A person approves, corrects or rejects"),
  };
  for (const name of NODES) setNode(name, "", el("p", { class: "waiting" }, idle[name]));
}

function follow(name) {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const node = $(`node-${name}`);
  const box = node.getBoundingClientRect();
  if (box.bottom > innerHeight || box.top < 0) node.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
}

function busy(name, text) {
  setNode(name, "busy", el("p", { class: "waiting" }, text));
  follow(name);
}

/** Zones encadrées sur la carte, et le gros plan de chacune tel que le CNN le reçoit. */
function boardView(v) {
  const [width, height] = v.image_size;
  const stage = el("div", { class: "board" }, el("img", { src: previewUrl, alt: v.board_model ? tr(`Carte modèle ${v.board_model}`, `Board model ${v.board_model}`) : tr("Carte entière", "Whole board") }));
  const zones = el("ol", { class: "zones" });
  const photo = new Image();
  const crops = v.regions.map((r, i) => {
    const [x0, y0, x1, y1] = r.box;
    const state = r.needs_human_review ? "doubt" : "";
    // Trop près du haut, l'étiquette serait coupée par le bord de la photo : elle passe dans le cadre.
    const frame = el("span", { class: `frame ${state} ${y0 / height < 0.12 ? "top-edge" : ""}` }, el("b", {}, String(i + 1)));
    Object.assign(frame.style, { left: `${x0 / width * 100}%`, top: `${y0 / height * 100}%`, width: `${(x1 - x0) / width * 100}%`, height: `${(y1 - y0) / height * 100}%` });
    stage.append(frame);
    const crop = el("canvas", { width: 224, height: 224, "aria-hidden": "true" });
    zones.append(el("li", { class: state }, crop,
      el("div", {}, el("b", {}, `${i + 1}. ${r.defect_class !== "normal_ok" ? nameOf(r) : tr("Aucun défaut reconnu", "No defect recognised")}`), tr(`Confiance ${percent(r.confidence)}`, `Confidence ${percent(r.confidence)}`),
        r.needs_human_review ? el("span", { class: "unsure" }, tr("À vérifier", "To check")) : null)));
    return [crop, x0, y0, x1 - x0, y1 - y0];
  });
  photo.addEventListener("load", () => crops.forEach(([c, x, y, w, h]) => c.getContext("2d").drawImage(photo, x, y, w, h, 0, 0, 224, 224)));
  photo.src = previewUrl;
  return el("div", { class: "board-row" }, stage, zones);
}

function showVision(v) {
  const board = Boolean(v.located_by);
  const yolo = v.located_by === "yolo";
  const found = yolo
    ? tr(`Pas de photo saine de cette carte : zones cherchées par YOLO, ${seconds(v.locate_time_ms)}. Sur nos cartes de test, il trouve environ 9 défauts sur 10 : une zone non signalée peut être mauvaise.`, `No healthy photo of this board: zones searched by YOLO, ${seconds(v.locate_time_ms)}. On our test boards it finds about 9 defects out of 10, so an unflagged zone can still be bad.`)
    : tr(`Zones trouvées en comparant la photo à une carte saine du modèle ${v.board_model}, ${seconds(v.locate_time_ms)}.`, `Zones found by comparing the photo with a healthy board of model ${v.board_model}, ${seconds(v.locate_time_ms)}.`);
  const located = board ? el("p", { class: "origin" }, v.regions.length ? tr(`${found} Chaque zone est ensuite nommée par le CNN.`, `${found} The CNN then names each zone.`) : found) : null;
  if (yolo && !v.regions.length) {
    setNode("vision", "done alert", el("p", { class: "verdict" }, tr("Aucune zone signalée", "No zone flagged")),
      el("p", { class: "banner" }, tr("Cela ne prouve pas que la carte est bonne : elle part en revue humaine.", "This does not prove that the board is good: it goes to human review.")), located);
    return;
  }
  if (board && !v.regions.length) {
    setNode("vision", "done", el("p", { class: "verdict" }, tr("Aucune différence", "No difference")), located);
    return;
  }
  // Des zones signalées, toutes jugées normales par le CNN : surtout pas « Conforme » en titre.
  if (board && !v.is_defective) {
    setNode("vision", "done alert", el("p", { class: "verdict" }, tr("Zones à vérifier", "Zones to check")),
      el("p", { class: "banner" }, tr("Le CNN ne reconnaît aucun défaut dans ces zones, mais elles restent suspectes : la carte part en revue humaine.", "The CNN recognises no defect in these zones, but they remain suspect: the board goes to human review.")),
      boardView(v), located, origin("vision", v.inference_time_ms));
    return;
  }
  const gauge = el("div", { class: "gauge", role: "img", "aria-label": tr(`Confiance ${percent(v.confidence)}, seuil ${percent(v.review_threshold)}`, `Confidence ${percent(v.confidence)}, threshold ${percent(v.review_threshold)}`) },
    el("i"), el("b"), el("span", {}, tr(`Seuil de revue ${percent(v.review_threshold)}`, `Review threshold ${percent(v.review_threshold)}`)));
  gauge.children[0].style.width = `${v.confidence * 100}%`;
  gauge.children[1].style.left = gauge.children[2].style.left = `${v.review_threshold * 100}%`;
  // Près du bout de la barre, l'étiquette centrée déborderait de la page.
  if (v.review_threshold > 0.8) Object.assign(gauge.children[2].style, { left: "auto", right: "0", transform: "none" });
  const several = new Set(v.regions.map((r) => r.defect_class).filter((c) => c !== "normal_ok")).size > 1;
  setNode("vision", v.is_defective || v.needs_human_review ? "done alert" : "done",
    el("div", { class: "vision-row" },
      el("p", { class: "verdict" }, nameOf(v), board && v.regions.length > 1 ? el("small", {}, several
        ? tr(`Défaut le plus grave, ${v.regions.length} zones trouvées`, `Most serious defect, ${v.regions.length} zones found`)
        : tr(`${v.regions.length} zones trouvées`, `${v.regions.length} zones found`)) : null),
      el("div", {}, el("p", {}, tr(`Confiance ${percent(v.confidence)}`, `Confidence ${percent(v.confidence)}`)), gauge)),
    v.needs_human_review ? el("p", { class: "banner" }, board ? tr("Au moins une zone est douteuse : la carte part en revue humaine.", "At least one zone is doubtful: the board goes to human review.") : tr("Confiance sous le seuil : la carte part en revue humaine.", "Confidence below the threshold: the board goes to human review.")) : null,
    board ? boardView(v) : null,
    located,
    origin("vision", v.inference_time_ms));
}

function showTicket(n) {
  const fact = (label, value, key, cls = "") => {
    const sure = n.confidences?.[key] ?? n.confidence;
    return el("div", {}, el("dt", {}, label), el("dd", { class: cls }, value),
      el("dd", { class: sure < UNSURE[key] ? "unsure" : "sure" }, `${sure < UNSURE[key] ? tr("À confirmer, confiance", "To confirm, confidence") : tr("Confiance", "Confidence")} ${percent(sure)}`));
  };
  setNode("nlp", "done",
    el("dl", { class: "facts" },
      fact(tr("Urgence", "Urgency"), URGENCY[n.urgency] ?? n.urgency, "urgency", ["high", "critical"].includes(n.urgency) ? "urgent" : ""),
      fact(tr("Ligne", "Line"), SUBSYSTEM[n.subsystem] ?? n.subsystem, "subsystem"),
      fact(tr("Panne", "Fault"), FAILURE[n.failure_mode] ?? n.failure_mode, "failure_mode")),
    origin("nlp"));
}

const stepNumber = (ref) => ref.match(/\d+(?:\.\d+)*\s*$/)?.[0].trim() ?? ref;
const passageId = (doc, step) => `passage-${doc}-${step}`;

/** D'où vient l'étape : ses documents, ou l'aveu qu'elle n'en a pas. */
function passageSources(chunk) {
  if (!chunk.support) return null;
  if (!chunk.sources.length) return el("p", { class: "sources" }, tr("Règle de l'équipe, sans source publiée", "Team rule, no published source"));
  const links = chunk.sources.flatMap((s, i) => [i ? "\u00a0; " : "",
    s.url.startsWith("https://") ? el("a", { href: s.url, target: "_blank", rel: "noopener noreferrer", title: s.title }, `${s.organisation}${s.date ? `, ${s.date.slice(0, 4)}` : ""}`) : s.organisation]);
  return el("p", { class: "sources" }, chunk.support === "inferred" ? tr("Déduit d'un défaut voisin, d'après ", "Inferred from a similar defect, based on ") : tr("Source\u00a0: ", "Source: "), ...links);
}

function showPassages(rag) {
  if (!rag.chunks.length) {
    setNode("rag", "done alert", el("p", { class: "banner" }, tr("Aucune procédure ne correspond. Le rapport sera refusé, sans appel au modèle.", "No procedure matches. The report will be refused, without calling the model.")), origin("rag"));
    return;
  }
  const list = (chunks) => el("ul", { class: "passages" }, ...chunks.map((c, i) =>
    el("li", { id: passageId(c.doc_id, stepNumber(c.step_ref)) },
      el("div", {}, el("b", {}, c.doc_id), tr(`Étape ${stepNumber(c.step_ref)}`, `Step ${stepNumber(c.step_ref)}`)),
      el("div", {}, c.doc_id === chunks[i - 1]?.doc_id ? null : el("b", {}, c.source_title), c.content, passageSources(c)))));
  const classes = [...new Set(rag.chunks.map((c) => c.for_defect).filter(Boolean))];
  if (!classes.length) {
    setNode("rag", "done", list(rag.chunks), origin("rag"));
    return;
  }
  // Plusieurs types de défauts : une procédure repliée par type, sinon la page ne montrerait plus que les passages.
  const group = (title, chunks) => el("details", { class: "procedure" },
    el("summary", {}, el("b", {}, title), ` ${[...new Set(chunks.map((c) => c.doc_id))].join(", ")}`), list(chunks));
  const safety = rag.chunks.filter((c) => !c.for_defect);
  setNode("rag", "done",
    ...classes.map((k) => group(DEFECT[k] ?? k, rag.chunks.filter((c) => c.for_defect === k))),
    safety.length ? group(tr("Sécurité", "Safety"), safety) : null,
    origin("rag"));
}

/* ---------- Rapport ---------- */

const CITATION = /\[([A-Z]+-[A-Z0-9-]+),\s*Step\s+(\d+(?:\.\d+)*)\]/g;

function lightPassage(doc, step) {
  document.querySelectorAll(".passages .lit").forEach((n) => n.classList.remove("lit"));
  const target = $(passageId(doc, step));
  if (!target) return;
  target.classList.add("lit");
  const folded = target.closest("details");
  if (folded) folded.open = true;
  target.scrollIntoView({ behavior: "smooth", block: "center" });
}

function withCitations(tag, text) {
  const node = el(tag);
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    node.append(text.slice(last, match.index));
    node.append(el("button", { type: "button", class: "cite", title: tr("Voir le passage", "Show the passage"), on: { click: () => lightPassage(match[1], match[2]) } },
      tr(`${match[1]}, étape ${match[2]}`, `${match[1]}, step ${match[2]}`)));
    last = match.index + match[0].length;
  }
  node.append(text.slice(last));
  return node;
}

const zoneList = (zones) => (zones.length === 1 ? `Zone ${zones[0]}` : tr(`Zones ${zones.slice(0, -1).join(", ")} et ${zones.at(-1)}`, `Zones ${zones.slice(0, -1).join(", ")} and ${zones.at(-1)}`));

function sectionHead(s, i) {
  return el("header", {},
    el("h3", {}, `${i + 1}. ${nameOf(s)}`),
    el("p", {}, el("span", { class: `severity ${s.severity}` }, SEVERITY[s.severity]),
      `${zoneList(s.zones)}, ${tr("confiance", "confidence")} ${percent(s.confidence)}`,
      s.needs_human_review ? el("span", { class: "unsure" }, tr("À vérifier", "To check")) : null));
}

function sectionPaper(s, i) {
  return el("section", { class: "defect-part" }, sectionHead(s, i),
    el("h4", {}, tr("Cause probable", "Probable cause")), withCitations("p", s.probable_root_cause),
    el("h4", {}, tr("Actions correctives", "Corrective actions")), el("ul", {}, ...s.corrective_actions.map((t) => withCitations("li", t))));
}

/** Actions qui valent pour toute la carte : le serveur les met avant celles de chaque défaut. */
function boardActions(report) {
  const own = report.sections.reduce((n, s) => n + s.corrective_actions.length, 0);
  return report.corrective_actions.slice(0, report.corrective_actions.length - own);
}

function reportPaper(report) {
  if (report.sections?.length) {
    const first = boardActions(report);
    return el("article", { class: "paper" },
      el("h3", {}, tr("Résumé", "Summary")), el("p", {}, report.event_summary),
      ...(first.length ? [el("h3", {}, tr("À faire d'abord", "Do first")), el("ul", {}, ...first.map((t) => withCitations("li", t)))] : []),
      ...report.sections.map(sectionPaper),
      el("h3", {}, tr("Sécurité", "Safety")), el("ul", {}, ...report.safety_measures.map((t) => withCitations("li", t))));
  }
  return el("article", { class: "paper" },
    el("h3", {}, tr("Résumé", "Summary")), el("p", {}, report.event_summary),
    el("h3", {}, tr("Défaut", "Defect")), el("p", { class: "defect" }, report.detected_defect),
    el("h3", {}, tr("Cause probable", "Probable cause")), withCitations("p", report.probable_root_cause),
    el("h3", {}, tr("Actions correctives", "Corrective actions")), el("ul", {}, ...report.corrective_actions.map((t) => withCitations("li", t))),
    el("h3", {}, tr("Sécurité", "Safety")), el("ul", {}, ...report.safety_measures.map((t) => withCitations("li", t))));
}

function writtenBy(result) {
  if (result.report_source === "llm") return origin("llm", result.timings_ms.llm);
  const text = result.report_source === "quotes"
    ? tr("Passages SOP recopiés, sans rédaction par le modèle", "SOP passages copied, not written by the model")
    : tr("Texte fixé par les règles, sans appel au modèle", "Text set by the rules, without calling the model");
  return el("p", { class: "origin" }, text);
}

function showReport(result, report = result.report) {
  setNode("report", result.route === "no_sop" ? "done alert" : "done",
    reportPaper(report),
    result.notices.length ? el("ul", { class: "notices" }, ...result.notices.map((n) => el("li", {}, n))) : null,
    writtenBy(result));
}

/* ---------- Validation humaine ---------- */

const tidy = (areas) => areas.map((a) => a.value.trim()).filter(Boolean);

function citationsOf(report) {
  const prose = [report.probable_root_cause, ...report.corrective_actions, ...report.safety_measures].join("\n");
  return [...new Set([...prose.matchAll(CITATION)].map((m) => `[${m[1]}, Step ${m[2]}]`))];
}

function editSections(r, area) {
  const summary = area(r.event_summary, tr("Résumé", "Summary"));
  const first = boardActions(r).map((t, i) => area(t, tr(`À faire d'abord ${i + 1}`, `Do first ${i + 1}`)));
  const parts = r.sections.map((s) => ({
    s, cause: area(s.probable_root_cause, tr(`Cause probable, ${nameOf(s)}`, `Probable cause, ${nameOf(s)}`)),
    actions: s.corrective_actions.map((t, i) => area(t, `Action ${i + 1}, ${nameOf(s)}`)),
  }));
  const safety = r.safety_measures.map((t, i) => area(t, tr(`Consigne de sécurité ${i + 1}`, `Safety instruction ${i + 1}`)));
  setNode("report", "done",
    el("div", { class: "paper" },
      el("h3", {}, tr("Résumé", "Summary")), summary, ...(first.length ? [el("h3", {}, tr("À faire d'abord", "Do first")), ...first] : []),
      ...parts.map((p, i) => el("section", { class: "defect-part" }, sectionHead(p.s, i),
        el("h4", {}, tr("Cause probable", "Probable cause")), p.cause, el("h4", {}, tr("Actions correctives", "Corrective actions")), ...p.actions)),
      el("h3", {}, tr("Sécurité", "Safety")), ...safety,
      el("p", { class: "origin" }, tr("Vider une case supprime sa ligne. La version d'origine reste dans l'historique.", "Emptying a box deletes its line. The original version stays in the history."))));
  summary.focus({ preventScroll: true });
  follow("report");
  return () => {
    const sections = parts.map((p) => ({ ...p.s, probable_root_cause: p.cause.value.trim(), corrective_actions: tidy(p.actions) }));
    const report = {
      event_summary: summary.value.trim(), detected_defect: r.detected_defect,
      probable_root_cause: sections.map((s) => `${nameOf(s)}${tr(" ", "")}: ${s.probable_root_cause}`).join("\n"),
      corrective_actions: [...tidy(first), ...sections.flatMap((s) => s.corrective_actions.map((t) => `${nameOf(s)}${tr(" ", "")}: ${t}`))],
      safety_measures: tidy(safety), citations: [], requires_human_validation: true, sections,
    };
    report.citations = citationsOf(report);
    return report;
  };
}

function editReport(result) {
  const area = (value, label) => {
    const node = el("textarea", { value, "aria-label": label });
    node.rows = Math.max(2, Math.ceil(value.length / 85));
    return node;
  };
  const r = result.report;
  if (r.sections?.length) return editSections(r, area);
  const summary = area(r.event_summary, tr("Résumé", "Summary"));
  const defect = area(r.detected_defect, tr("Défaut", "Defect"));
  const cause = area(r.probable_root_cause, tr("Cause probable", "Probable cause"));
  const actions = r.corrective_actions.map((t, i) => area(t, `Action ${i + 1}`));
  const safety = r.safety_measures.map((t, i) => area(t, tr(`Consigne de sécurité ${i + 1}`, `Safety instruction ${i + 1}`)));
  setNode("report", "done",
    el("div", { class: "paper" },
      el("h3", {}, tr("Résumé", "Summary")), summary, el("h3", {}, tr("Défaut", "Defect")), defect, el("h3", {}, tr("Cause probable", "Probable cause")), cause,
      el("h3", {}, tr("Actions correctives", "Corrective actions")), ...actions, el("h3", {}, tr("Sécurité", "Safety")), ...safety,
      el("p", { class: "origin" }, tr("Vider une case supprime sa ligne. La version d'origine reste dans l'historique.", "Emptying a box deletes its line. The original version stays in the history."))));
  summary.focus({ preventScroll: true });
  follow("report");
  return () => {
    const report = {
      event_summary: summary.value.trim(), detected_defect: defect.value.trim(), probable_root_cause: cause.value.trim(),
      corrective_actions: tidy(actions), safety_measures: tidy(safety), citations: [], requires_human_validation: true,
    };
    report.citations = citationsOf(report);
    return report;
  };
}

function showReview(result) {
  if (!result.report.requires_human_validation) {
    setNode("review", "done", el("p", {}, tr("Carte conforme et confiance au-dessus du seuil : aucune validation demandée.", "Board conforms and confidence is above the threshold: no approval needed.")));
    return;
  }
  const name = el("input", { id: "reviewer", maxLength: 80, autocomplete: "off", value: localStorage.getItem("inspectra-reviewer") ?? "" });
  const error = el("p", { class: "error", role: "alert", hidden: true });
  const buttons = el("div", { class: "actions" });
  let collect = null;

  async function decide(decision) {
    if (!name.value.trim()) {
      error.textContent = tr("Indiquer votre nom avant de décider.", "Enter your name before deciding.");
      error.hidden = false;
      name.focus();
      return;
    }
    error.hidden = true;
    const all = [...buttons.children];
    all.forEach((b) => { b.disabled = true; });
    try {
      const report = decision === "corrected" ? collect() : null;
      const saved = await (await api(`/analyses/${result.analysis_id}/review`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision, reviewer: name.value, report }),
      })).json();
      localStorage.setItem("inspectra-reviewer", name.value.trim());
      if (current !== result) return;
      showReport(result, saved.final_report ?? result.report);
      setNode("review", decision === "rejected" ? "done alert" : "done",
        el("p", { class: `decided ${decision}` }, tr(`${DECISION[decision]} par ${saved.reviewer}`, `${DECISION[decision]} by ${saved.reviewer}`)),
        el("p", { class: "origin" }, tr(`Enregistré le ${new Date(saved.decided_at).toLocaleString("fr-FR")}, analyse ${saved.id}`, `Saved on ${new Date(saved.decided_at).toLocaleString(LOCALE)}, analysis ${saved.id}`)));
      follow("review");
    } catch (problem) {
      error.textContent = problem.message;
      error.hidden = false;
      all.forEach((b) => { b.disabled = false; });
    }
  }

  const button = (cls, text, click) => el("button", { type: "button", class: cls, on: { click } }, text);
  function choose() {
    collect = null;
    buttons.replaceChildren(
      button("primary", tr("Valider le rapport", "Approve the report"), () => decide("validated")),
      button("secondary", tr("Corriger", "Edit the report"), () => {
        collect = editReport(result);
        buttons.replaceChildren(
          button("primary", tr("Enregistrer la correction", "Save the correction"), () => decide("corrected")),
          button("secondary", tr("Annuler", "Cancel"), () => { showReport(result); choose(); }));
      }),
      button("plain", tr("Rejeter", "Reject"), () => decide("rejected")));
  }
  choose();
  setNode("review", "busy",
    result.review_reasons.length ? el("p", { class: "banner" }, tr(`Revue attentive demandée. ${result.review_reasons.join(". ")}.`, `Careful review requested. ${result.review_reasons.join(". ")}.`)) : null,
    el("div", { class: "reviewer" }, el("label", { class: "label", for: "reviewer" }, tr("Votre nom", "Your name")), name), buttons, error);
}

/* ---------- Analyse ---------- */

async function* readLines(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
  }
}

async function analyze(event) {
  event.preventDefault();
  const ticket = $("ticket").value.trim();
  const error = $("form-error");
  error.hidden = true;
  if (!imageFile && !ticket) {
    error.textContent = tr("Ajouter une photo ou un ticket.", "Add a photo or a ticket.");
    error.hidden = false;
    return;
  }
  const form = new FormData();
  if (imageFile) form.append("image", imageFile);
  if (ticket) form.append("ticket_text", ticket);

  $("run").disabled = true;
  $("run").textContent = tr("Analyse en cours", "Analysis running");
  $("intake").inert = true; // la photo et le ticket affichés restent ceux de l'analyse en cours
  current = null;
  resetChain();
  if (!imageFile) setNode("vision", "skipped", el("p", {}, tr("Pas de photo fournie.", "No photo provided.")));
  if (!ticket) setNode("nlp", "skipped", el("p", {}, tr("Pas de ticket fourni.", "No ticket provided.")));
  busy(imageFile ? "vision" : "nlp", tr("Lecture en cours", "Reading"));

  let clock = null;
  let total = 0;
  let written = 0;
  try {
    const response = await api("/analyze/stream", { method: "POST", body: form });
    let shownAt = performance.now();
    for await (const { step, data } of readLines(response)) {
      if (step === "error") throw new Error(data.detail);
      await pause(Math.max(0, MIN_STEP_MS - (performance.now() - shownAt)));
      shownAt = performance.now();
      if (step === "vision") {
        showVision(data);
        if (data.regions?.length) {
          follow("vision");
          await pause(BOARD_VIEW_MS);
        }
        busy(ticket ? "nlp" : "rag", ticket ? tr("Lecture du ticket", "Reading the ticket") : tr("Recherche des procédures", "Searching the procedures"));
      } else if (step === "nlp") {
        showTicket(data);
        busy("rag", tr("Recherche des procédures", "Searching the procedures"));
      } else if (step === "rag") {
        showPassages(data);
        const label = el("p", { class: "waiting" });
        const start = performance.now();
        total = new Set(data.chunks.map((c) => c.for_defect).filter(Boolean)).size;
        const tick = () => {
          const part = total ? tr(`défaut ${Math.min(written + 1, total)} sur ${total}, `, `defect ${Math.min(written + 1, total)} of ${total}, `) : "";
          label.textContent = tr(`Rédaction et contrôle des sources, ${part}${Math.round((performance.now() - start) / 1000)} s`, `Writing and checking sources, ${part}${Math.round((performance.now() - start) / 1000)} s`);
        };
        tick();
        clock = setInterval(tick, 1000);
        setNode("report", "busy", el("div", { class: "paper", hidden: true }), label);
        follow("rag");
      } else if (step === "section") {
        // Le défaut le plus grave se lit pendant que les suivants s'écrivent.
        const paper = $("node-report").querySelector(".paper");
        paper.hidden = false;
        paper.append(sectionPaper(data, written));
        written += 1;
        if (written === 1) follow("report");
      } else if (step === "done") {
        clearInterval(clock);
        current = data;
        setBricks(data.bricks);
        if (data.route === "conform") setNode("rag", "skipped", el("p", {}, tr("Carte conforme : ni recherche ni rédaction.", "Board conforms: no search and no writing.")));
        showReport(data);
        showReview(data);
        follow("report");
      }
    }
    if (!current) throw new Error(tr("L'analyse s'est arrêtée avant la fin. Relancer l'analyse.", "The analysis stopped before the end. Run it again."));
  } catch (problem) {
    error.textContent = problem instanceof TypeError ? tr("Serveur injoignable. Vérifier que l'application est lancée.", "Server unreachable. Check that the application is running.") : problem.message;
    error.hidden = false;
    for (const name of NODES) {
      if ($(`node-${name}`).classList.contains("busy")) setNode(name, "", el("p", { class: "waiting" }, tr("Interrompu", "Interrupted")));
    }
  } finally {
    clearInterval(clock);
    $("intake").inert = false;
    $("run").disabled = false;
    $("run").textContent = tr("Analyser la carte", "Analyse the board");
  }
}

/* ---------- Entrées ---------- */

/** Nouvelle photo ou nouveau ticket : les résultats affichés ne leur correspondent plus. */
function discardResults() {
  current = null;
  $("form-error").hidden = true;
  resetChain();
  scrollTo({ top: 0 });
}

function setImage(file) {
  discardResults();
  imageFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = file ? URL.createObjectURL(file) : null;
  $("preview").hidden = !file;
  if (file) $("preview").src = previewUrl;
  $("drop-hint").hidden = Boolean(file);
  $("filename").textContent = file ? file.name : "";
}

function setupDrop() {
  const drop = $("drop");
  $("image").addEventListener("change", (e) => { if (e.target.files[0]) setImage(e.target.files[0]); });
  for (const type of ["dragover", "drop"]) addEventListener(type, (e) => e.preventDefault());
  drop.addEventListener("dragover", () => drop.classList.add("over"));
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    drop.classList.remove("over");
    if (e.dataTransfer.files[0]) setImage(e.dataTransfer.files[0]);
  });
}

async function loadSamples() {
  const samples = await (await api("/samples")).json();
  $("samples").hidden = samples.length === 0;
  const real = samples[0]?.image.startsWith("reel/");
  $("samples-label").textContent = real ? tr("Cas d'exemple, vraies photos", "Example cases, real photos") : tr("Cas d'exemple, images dessinées", "Example cases, drawn images");
  $("sample-list").replaceChildren(...samples.map((s) => el("button", {
    type: "button",
    on: { click: async () => {
      const choice = ++sampleChoice;
      const blob = await (await api(`/samples/files/${encodeURI(s.image)}`)).blob();
      if (choice !== sampleChoice || $("intake").inert) return; // un autre exemple ou une analyse est passé devant
      setImage(new File([blob], s.image.split("/").pop(), { type: blob.type }));
      $("ticket").value = s.ticket;
    } },
  }, s.label)));
}

/** Le premier rapport attendrait le chargement de Qwen : on le montre tant qu'il n'est pas prêt. */
async function watchModel() {
  const label = $("llm-state");
  for (;;) {
    const health = await (await api("/health")).json();
    setBricks(health.bricks);
    if (health.llm_state !== "loading") {
      label.textContent = health.llm_state === "ready" ? tr("Qwen prêt", "Qwen ready") : "";
      label.hidden = health.llm_state !== "ready";
      return;
    }
    label.textContent = tr("Qwen se charge, attendre avant la première analyse", "Qwen is loading, wait before the first analysis");
    label.hidden = false;
    await pause(1500);
  }
}

async function openHistory() {
  const rows = await (await api("/analyses")).json();
  const cell = (text) => el("td", {}, text ?? "");
  $("history-body").replaceChildren(rows.length
    ? el("table", {},
      el("thead", {}, el("tr", {}, ...tr(["Date", "Image", "Défaut", "Décision"], ["Date", "Image", "Defect", "Decision"]).map((h) => el("th", {}, h)))),
      el("tbody", {}, ...rows.map((r) => el("tr", {},
        cell(new Date(r.created_at).toLocaleString(LOCALE, { dateStyle: "short", timeStyle: "short" })),
        cell(r.image_name ?? tr("Ticket seul", "Ticket only")), cell(r.detected_defect),
        cell(r.decision ? tr(`${DECISION[r.decision]} par ${r.reviewer}`, `${DECISION[r.decision]} by ${r.reviewer}`) : tr("Sans décision", "No decision"))))))
    : el("p", {}, tr("Aucune analyse pour l'instant.", "No analysis yet.")));
  $("history").showModal();
}

addEventListener("DOMContentLoaded", () => {
  if (ENGLISH) {
    document.querySelectorAll("[data-en]").forEach((n) => { n.textContent = n.dataset.en; });
    $("ticket").placeholder = "What the operator saw, and on which line";
    $("intake").setAttribute("aria-label", "Board to analyse");
  }
  resetChain();
  setupDrop();
  $("intake").addEventListener("submit", analyze);
  $("open-history").addEventListener("click", openHistory);
  $("close-history").addEventListener("click", () => $("history").close());
  $("ticket").addEventListener("input", discardResults);
  watchModel().catch(() => {
    $("mode").textContent = tr("Serveur injoignable. Vérifier que l'application est lancée.", "Server unreachable. Check that the application is running.");
  });
  loadSamples().catch(() => {});
});
