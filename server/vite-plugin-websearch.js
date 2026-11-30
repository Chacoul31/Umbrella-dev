// vite-plugin-websearch.js — « cerveau » de la recherche, côté Node (aucune dépendance en dehors de vite)
//
//   GET /__web/search?q=…    résultats bruts (titre, url, extrait)
//   GET /__web/context?q=…   classe la question, cherche, LIT les pages, extrait et classe les paragraphes,
//                            et renvoie { type, context, sources } prêt à donner au modèle
//
// Sources de recherche (la première qui répond) :
//   1. Brave Search (seulement si BRAVE_API_KEY est dans .env)   2. DuckDuckGo (page HTML, sans clé — pas d'API officielle)
//   + MDN (Mozilla) en tête pour les questions de programmation / web.
//
// Dans vite.config.js :
//   import webSearch from "./vite-plugin-websearch.js";
//   export default defineConfig({ plugins: [react(), webSearch() /* , vos autres plugins */] });
import { loadEnv } from "vite";
import { lookup } from "node:dns/promises";
import { isIP } from "node:net";
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync, existsSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36";
const DEV_RE = /\b(javascript|js|typescript|css|html|dom|api|http|fetch|promise|async|array|react|node|webgpu|webgl|canvas|svg|json|regex|web ?worker|service ?worker|flexbox|grid|localstorage)\b/i;
const MAX_CONTEXT_CHARS = 3600;   // ≈ 1000 tokens : lire plus ralentit beaucoup le modèle local
const MAX_PAGES = 4;
const PAGE_TIMEOUT = 5000;
const PAGE_MAX_BYTES = 1_500_000;
const cache = new Map();          // 10 min

const ENT = { quot: '"', apos: "'", amp: "&", lt: "<", gt: ">", nbsp: " ", times: "×", divide: "÷", minus: "−", plusmn: "±", deg: "°", micro: "µ", alpha: "α", beta: "β", hellip: "…", rsquo: "’", laquo: "«", raquo: "»", ndash: "–", mdash: "—" };
const decode = (t) => String(t || "").replace(/&#(\d+);/g, (_, d) => String.fromCodePoint(+d)).replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCodePoint(parseInt(h, 16))).replace(/&([a-z]+);/gi, (m, n) => ENT[n.toLowerCase()] ?? m);
export const strip = (t) => decode(String(t || "").replace(/<[^>]+>/g, "")).replace(/\s+/g, " ").trim();
const norm = (t) => String(t).toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "");

/* ───────────── 1. Classement de la question (règles ; en cas de doute → « faits ») ───────────── */
// \b ne gère pas les lettres accentuées en JavaScript : on utilise de vraies limites de mots Unicode
const W = (words) => new RegExp("(?<![\\p{L}\\p{N}])(?:" + words + ")(?![\\p{L}\\p{N}])", "iu");
const RE_GREET = W("hey|salut|bonjour|bonsoir|coucou|hello|yo|merci|ok|d'accord|ça va|ca va|comment ça va|comment ca va|à bientôt|au revoir");
const RE_ABOUT_ME = W("tu es qui|qui es[- ]tu|comment (?:tu )?t'?appelles?|présente[- ]toi|que sais[- ]tu faire");
const RE_CODE = W("(?:écris|ecris|génère|genere|corrige|donne)[^.?]{0,40}(?:code|fonction|script|programme|classe|requête sql)");
const RE_WRITE = W("écris|ecris|rédige|redige|compose|traduis|résume|resume|reformule");
const RE_EXO = W("calcule|calculer|détermine|determine|résous|resous|exercice|montre que");
export function classify(text) {
  const t = String(text).trim();
  if (RE_ABOUT_ME.test(t)) return "bavardage";
  if (t.length < 40 && RE_GREET.test(t) && !/\?/.test(t.replace(/ça va ?\?|ca va ?\?/i, ""))) return "bavardage";
  if (t.length < 4) return "bavardage";
  if (/```/.test(t) || RE_CODE.test(t)) return "bavardage";
  if (RE_WRITE.test(t) && !/\?/.test(t)) return "bavardage";
  if (RE_EXO.test(t) && /\d/.test(t)) return "exercice";
  return "faits"; // en cas de doute : chercher (perdre quelques secondes vaut mieux qu'inventer)
}

/* ───────────── 2. Requêtes (mots-clés, sans modèle) ───────────── */
const STOP_FR = new Set(("a à au aux avec ce ces cet cette ceci cela ça celui celle ceux comme comment dans de des du d elle elles en est es et eux il ils je j la le les leur leurs lui l ma mais me même mes moi mon ne ni nos notre nous on ou où par pas pour qu que quel quelle quels quelles qui quoi quand sa sans se ses si son sont sur ta te tes toi ton tu un une vos votre vous y " +
  "suis sommes êtes était étaient sera seront serait été être avoir ai as avons avez ont avait eu fait faire fais font peut peux peuvent veux veut dois doit " +
  "effectue effectuer recherche rechercher cherche chercher trouve trouver identifier identifie permettant permet utilise utiliser présente présenter explique expliquer donne donner dis dire parle parler sais savoir " +
  "calcule calculer détermine déterminer vérifie vérifier travail demandé consignes obligatoires internet web sur-internet sources source fiable fiables technique techniques étape chaque variable unités unité " +
  "exercice exercices actuel actuelle actuels actuellement aujourd hui dernier dernière derniers derniers svp stp s'il plait plaît merci bonjour salut moi").split(/\s+/));

export function keywordsQuery(s, max = 7) {
  const toks = String(s).toLowerCase().replace(/[’']/g, " ").replace(/[^\p{L}\p{N}\-\s]/gu, " ").split(/\s+/).filter(Boolean);
  const out = [];
  for (const w of toks) {
    if (STOP_FR.has(w) || w.length < 2) continue;
    if (!out.includes(w)) out.push(w);
    if (out.length >= max) break;
  }
  return out.join(" ");
}

export function buildQueries(text, type) {
  const fresh = /\b(actuel|actuelle|actuels|actuellement|aujourd'?\s?hui|dernier|dernière|récent|en ce moment)\b/i.test(text);
  const year = " " + new Date().getFullYear();
  const qs = [];
  if (type === "exercice") {
    const lines = String(text).split(/\n+/).map((l) => l.trim()).filter(Boolean);
    const title = lines[0] && lines[0].length < 140 ? lines[0] : "";
    for (const l of lines) if (/\b(formule|loi|définition|définir|principe|norme|théorème|relation|bilan)\b/i.test(l)) { const k = keywordsQuery(l, 7); if (k.split(" ").length >= 2) qs.push(k); }
    if (title) { const k = keywordsQuery(title, 7); if (k) qs.push(k); }
    if (!qs.length) qs.push(keywordsQuery(text, 7));
  } else qs.push(keywordsQuery(text, 7));
  return [...new Set(qs.filter(Boolean))].slice(0, 2).map((q) => (fresh ? q + year : q));
}

/* ───────────── 3. Recherche ───────────── */
async function brave(q, key, count, lang, country) {
  const api = new URL("https://api.search.brave.com/res/v1/web/search");
  api.searchParams.set("q", q); api.searchParams.set("count", String(count));
  api.searchParams.set("search_lang", lang); api.searchParams.set("country", country);
  const r = await fetch(api, { headers: { Accept: "application/json", "X-Subscription-Token": key }, signal: AbortSignal.timeout(6000) });
  if (!r.ok) throw new Error("Brave HTTP " + r.status);
  const j = await r.json();
  return ((j.web && j.web.results) || []).slice(0, count).map((x) => ({ title: strip(x.title), url: x.url, description: strip([x.description, ...(x.extra_snippets || [])].join(" ")).slice(0, 700) }));
}
export function parseDuckDuckGo(html, count = 5) {
  if (/anomaly|unusual traffic|captcha|If this error persists/i.test(html) && !/result__a/.test(html)) throw new Error("DuckDuckGo bloque la requête (captcha)");
  const titles = [...html.matchAll(/<a\b[^>]*class="[^"]*\bresult__a\b[^"]*"[^>]*>[\s\S]*?<\/a>/g)].map((m) => m[0]);
  const snippets = [...html.matchAll(/<a\b[^>]*class="[^"]*\bresult__snippet\b[^"]*"[^>]*>([\s\S]*?)<\/a>/g)].map((m) => m[1]);
  const out = [];
  titles.forEach((tag, i) => {
    let href = ((/href="([^"]+)"/.exec(tag) || [])[1] || "").replace(/&amp;/g, "&");
    const u = /[?&]uddg=([^&]+)/.exec(href);
    const url = u ? decodeURIComponent(u[1]) : href.startsWith("//") ? "https:" + href : href;
    if (!/^https?:\/\//.test(url) || /duckduckgo\.com\/y\.js/.test(url)) return;
    out.push({ title: strip(tag), url, description: strip(snippets[i] || "").slice(0, 600) });
  });
  return out.slice(0, count);
}
async function duckduckgo(q, count, lang, country) {
  const u = new URL("https://html.duckduckgo.com/html/");
  u.searchParams.set("q", q); u.searchParams.set("kl", (country || "FR").toLowerCase() + "-" + lang);
  const r = await fetch(u, { headers: { "User-Agent": UA, "Accept-Language": lang + ",en;q=0.8", Accept: "text/html" }, signal: AbortSignal.timeout(7000) });
  if (!r.ok) throw new Error("DuckDuckGo HTTP " + r.status);
  return parseDuckDuckGo(await r.text(), count);
}
export function parseMdn(j, count = 3) {
  return ((j && j.documents) || []).slice(0, count).map((d) => ({ title: "MDN — " + strip(d.title), url: "https://developer.mozilla.org" + d.mdn_url, description: strip(d.summary).slice(0, 600) }));
}
async function mdn(q, count, lang) {
  const u = new URL("https://developer.mozilla.org/api/v1/search");
  u.searchParams.set("q", q); u.searchParams.append("locale", lang); u.searchParams.append("locale", "en-US");
  const r = await fetch(u, { headers: { Accept: "application/json", "User-Agent": UA }, signal: AbortSignal.timeout(6000) });
  if (!r.ok) throw new Error("MDN HTTP " + r.status);
  return parseMdn(await r.json(), count);
}
async function wiki(q, count, lang) {
  const u = `https://${lang}.wikipedia.org/w/api.php?action=query&format=json&generator=search&gsrsearch=${encodeURIComponent(q)}&gsrlimit=${count}&prop=extracts|info&exintro=1&explaintext=1&exchars=700&exlimit=${count}&inprop=url`;
  const r = await fetch(u, { signal: AbortSignal.timeout(5000), headers: { "User-Agent": "OrionWebSearch/1.0" } });
  if (!r.ok) throw new Error("Wikipédia HTTP " + r.status);
  const j = await r.json();
  return Object.values((j.query && j.query.pages) || {}).sort((a, b) => (a.index || 0) - (b.index || 0))
    .filter((p) => p.extract && p.extract.length > 40)
    .map((p) => ({ title: "Wikipédia — " + p.title, url: p.fullurl, description: p.extract.trim() }));
}
export async function searchWeb(q, { key = "", lang = "fr", country = "FR", count = 5, src = "auto" } = {}) {
  const errors = []; let results = [], provider = "";
  const tryProv = async (name, fn) => {
    if (results.length) return;
    try { const r = await fn(); if (r.length) { results = r; provider = name; } else errors.push(name + " : aucun résultat"); }
    catch (e) { errors.push(name + " : " + (e && e.message)); }
  };
  if (src === "mdn") await tryProv("mdn", () => mdn(q, count, lang));
  else {
    if ((src === "auto" || src === "brave") && key) await tryProv("brave", () => brave(q, key, count, lang, country));
    if (src === "auto" || src === "ddg") await tryProv("duckduckgo", () => duckduckgo(q, count, lang, country));
    if (src === "auto" && DEV_RE.test(q)) {
      try { const m = await mdn(q, 2, lang); if (m.length) { results = [...m, ...results].slice(0, count + 1); provider += (provider ? "+" : "") + "mdn"; } }
      catch (e) { errors.push("mdn : " + (e && e.message)); }
    }
  }
  // Wikipédia en dernier rang (utile pour les faits stables ; souvent périmée pour les fonctions actuelles)
  if (src === "auto" && results.length < count + 1) {
    try { const w = await wiki(q, 2, lang); if (w.length) { const seen = new Set(results.map((x) => x.url)); results = [...results, ...w.filter((x) => !seen.has(x.url))]; provider += (provider ? "+" : "") + "wikipedia"; } }
    catch (e) { errors.push("wikipedia : " + (e && e.message)); }
  }
  return { provider, results, errors };
}

/* ───────────── 4. Lecture sécurisée des pages (anti-SSRF) ───────────── */
function isPrivateIp(ip) {
  if (ip.includes(":")) {
    const l = ip.toLowerCase();
    if (l === "::1" || l === "::" || l.startsWith("fc") || l.startsWith("fd") || l.startsWith("fe80")) return true;
    const m = /::ffff:(\d+\.\d+\.\d+\.\d+)$/.exec(l); return m ? isPrivateIp(m[1]) : false;
  }
  const [a, b] = ip.split(".").map(Number);
  return a === 0 || a === 10 || a === 127 || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127) || a >= 224;
}
async function assertPublic(u, allowPrivate) {
  if (!/^https?:$/.test(u.protocol)) throw new Error("protocole refusé");
  if (allowPrivate) return;
  const h = u.hostname.replace(/^\[|\]$/g, "");
  if (h === "localhost" || h.endsWith(".local") || h.endsWith(".internal")) throw new Error("adresse privée bloquée");
  const addrs = isIP(h) ? [{ address: h }] : await lookup(h, { all: true });
  if (addrs.some((a) => isPrivateIp(a.address))) throw new Error("adresse privée bloquée");
}
export async function fetchPage(url, { allowPrivate = false } = {}) {
  let u = new URL(url);
  for (let hop = 0; hop < 4; hop++) {
    await assertPublic(u, allowPrivate);
    const r = await fetch(u, { redirect: "manual", headers: { "User-Agent": UA, Accept: "text/html,text/plain;q=0.8", "Accept-Language": "fr,en;q=0.8" }, signal: AbortSignal.timeout(PAGE_TIMEOUT) });
    if (r.status >= 300 && r.status < 400 && r.headers.get("location")) { u = new URL(r.headers.get("location"), u); continue; }
    if (!r.ok) throw new Error("HTTP " + r.status);
    const ct = r.headers.get("content-type") || "";
    if (!/html|text\/plain/i.test(ct)) throw new Error("type non texte (" + ct.split(";")[0] + ")");
    const reader = r.body.getReader(); const chunks = []; let size = 0;
    for (;;) { const { done, value } = await reader.read(); if (done) break; size += value.length; chunks.push(value); if (size > PAGE_MAX_BYTES) { try { await reader.cancel(); } catch {} break; } }
    const buf = Buffer.concat(chunks);
    let label = (/charset=([\w-]+)/i.exec(ct) || [])[1] || (/<meta[^>]+charset=["']?([\w-]+)/i.exec(buf.subarray(0, 4096).toString("latin1")) || [])[1] || "utf-8";
    let html; try { html = new TextDecoder(label).decode(buf); } catch { html = buf.toString("utf8"); }
    return { url: u.href, html };
  }
  throw new Error("trop de redirections");
}

/* ───────────── 5. Extraction du texte utile ───────────── */
export function extractPage(html) {
  const title = strip((/<title[^>]*>([\s\S]*?)<\/title>/i.exec(html) || [])[1] || "");
  let h = html.replace(/<!--[\s\S]*?-->/g, " ").replace(/<(script|style|noscript|svg|nav|header|footer|aside|form|iframe|template|button|select)\b[\s\S]*?<\/\1>/gi, " ");
  const main = /<(main|article)\b[^>]*>([\s\S]*?)<\/\1>/i.exec(h);
  if (main && main[2].length > 800) h = main[2];
  h = h.replace(/<\/?(p|div|br|li|ul|ol|h[1-6]|tr|table|section|blockquote|pre|dd|dt)\b[^>]*>/gi, "\n").replace(/<\/(td|th)>/gi, " | ");
  const lines = decode(h.replace(/<[^>]+>/g, "")).split("\n").map((l) => l.replace(/\s+/g, " ").trim()).filter(Boolean);
  const seen = new Set(), paragraphs = [];
  for (const l of lines) {
    const keep = l.length >= 45 || (l.length >= 12 && /[=≈]/.test(l) && /\d/.test(l));
    if (!keep || /^(accueil|menu|connexion|s'inscrire|cookies?|©|copyright)/i.test(l)) continue;
    const k = l.slice(0, 60); if (seen.has(k)) continue; seen.add(k);
    paragraphs.push(l);
    if (paragraphs.length >= 400) break;
  }
  return { title, paragraphs };
}

/* ───────────── 6. Classement BM25 + troncature ───────────── */
export function rankParagraphs(items, query, wantFormula) {
  const qt = [...new Set(norm(query).split(/[^a-z0-9]+/).filter((w) => w.length >= 3 && !STOP_FR.has(w)))];
  if (!qt.length) return items.map((p) => ({ ...p, score: 0 }));
  const docs = items.map((p) => norm(p.text).split(/[^a-z0-9]+/).filter(Boolean));
  const N = docs.length || 1, avg = docs.reduce((s, d) => s + d.length, 0) / N || 1;
  const df = Object.fromEntries(qt.map((w) => [w, docs.filter((d) => d.includes(w)).length]));
  return items.map((p, i) => {
    const d = docs[i]; let sc = 0;
    for (const w of qt) {
      const f = d.filter((x) => x === w).length; if (!f) continue;
      const idf = Math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5));
      sc += idf * ((f * 2.2) / (f + 1.2 * (0.25 + 0.75 * (d.length / avg))));
    }
    if (wantFormula && /[=≈]/.test(p.text) && /\d|[A-Za-z]/.test(p.text)) sc *= 1.25;
    return { ...p, score: sc };
  }).sort((a, b) => b.score - a.score);
}
const clip = (t, n = 650) => (t.length <= n ? t : t.slice(0, n).replace(/\s+\S*$/, "") + "…");
const domain = (u) => { try { return new URL(u).hostname.replace(/^www\./, ""); } catch { return u; } };

/* ───────────── 7. Assemblage : { type, context, sources } ───────────── */
export async function buildContext(text, { search = searchWeb, getPage = fetchPage, searchOpts = {}, pageOpts = {} } = {}) {
  const t0 = Date.now();
  const type = classify(text);
  if (type === "bavardage") return { type, context: "", sources: [], queries: [], ms: 0 };
  const queries = buildQueries(text, type);
  if (!queries.length) return { type, context: "", sources: [], queries, ms: Date.now() - t0 };
  const found = []; const errors = [];
  for (const r of await Promise.all(queries.map((q) => search(q, searchOpts)))) { errors.push(...(r.errors || [])); found.push(...r.results); }
  const urls = new Set(); const hits = found.filter((h) => h.url && !urls.has(h.url) && urls.add(h.url)).slice(0, MAX_PAGES);
  const pages = await Promise.all(hits.map(async (h) => {
    try { const p = await getPage(h.url, pageOpts); const x = extractPage(p.html); return { hit: h, paragraphs: x.paragraphs }; }
    catch (e) { errors.push(domain(h.url) + " : " + (e && e.message)); return { hit: h, paragraphs: [] }; }
  }));
  const wantFormula = /\b(formule|loi|relation|calcul|bilan|équation)\b/i.test(text);
  const items = [];
  pages.forEach((p, i) => { for (const para of p.paragraphs) items.push({ page: i, text: para }); if (p.hit.description) items.push({ page: i, text: p.hit.description, snippet: true }); });
  let ranked = rankParagraphs(items, queries.join(" "), wantFormula);
  // « Qui est X » / nom seul : on ne garde que les pages dont le titre est X (pas un stade, un article connexe…) et un contexte court
  const qWords = (queries[0] || "").split(/\s+/).filter(Boolean);
  const entity = type === "faits" && qWords.length > 0 && qWords.length <= 3 &&
    (/^\s*(qui\s+(est|était|sont)|c'est\s+qui|parle[- ]moi\s+de|présente[- ]moi)(?![\p{L}])/iu.test(text) || text.trim().split(/\s+/).length <= 3);
  let budget = MAX_CONTEXT_CHARS, perPageMax = 3;
  if (entity) {
    const nrm = (x) => strip(x).toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
    const qn = qWords.map(nrm);
    const slack = qWords.length === 1 ? 1 : 0;
    const okPage = hits.map((h) => {
      const tw = nrm((h.title || "").replace(/^Wikip[ée]dia\s*[—-]\s*/i, "")).split(/[^a-z0-9]+/).filter(Boolean);
      return qn.every((w) => tw.includes(w)) && tw.length <= qn.length + slack;
    });
    if (okPage.some(Boolean)) ranked = ranked.filter((it) => okPage[it.page]);
    budget = 1100; perPageMax = 2;
  }
  const perPage = new Map(); const chosen = []; let total = 0;
  for (const it of ranked) {
    if (it.score <= 0 && chosen.length) break;
    if ((perPage.get(it.page) || 0) >= perPageMax) continue;
    const c = clip(it.text); if (total + c.length > budget) continue;
    chosen.push({ page: it.page, text: c }); perPage.set(it.page, (perPage.get(it.page) || 0) + 1); total += c.length;
  }
  const order = [...new Set(chosen.map((c) => c.page))].sort((a, b) => a - b);
  let context = "", sources = [];
  order.forEach((pi) => {
    const h = hits[pi]; sources.push({ title: (h.title || domain(h.url)) + " — " + domain(h.url), url: h.url });
    context += `[${sources.length}] ${h.title || domain(h.url)} (${domain(h.url)})\n` + chosen.filter((c) => c.page === pi).map((c) => c.text).join("\n") + "\n";
  });
  return { type, entity, context, sources, queries, pagesRead: pages.filter((p) => p.paragraphs.length).length, ms: Date.now() - t0, errors: errors.slice(0, 6) };
}

/* ───────────── 8. Exécution de code JavaScript (bac à sable Node « permission model ») ─────────────
   Le code s'exécute dans un processus Node séparé, sans droit d'écriture, sans processus enfant, sans worker,
   avec lecture limitée à un dossier, environnement vide, 5 s maximum, sortie plafonnée.
   Si cette version de Node n'a pas le modèle de permissions, rien n'est exécuté (jamais sans protection).
   ⚠ Le réseau N'EST PAS bloqué par ce mécanisme : on n'exécute donc que du code que l'on a lu (bouton ▶ manuel). */
let _permFlag;
function permissionFlag() {
  if (_permFlag !== undefined) return _permFlag;
  _permFlag = null;
  for (const f of ["--permission", "--experimental-permission"]) {
    const r = spawnSync(process.execPath, [f, "-e", "0"], { encoding: "utf8", timeout: 5000 });
    if (r.status === 0) { _permFlag = f; break; }
  }
  return _permFlag;
}
export async function runJs(code, { dir = "", timeout = 5000, maxOut = 20000 } = {}) {
  const flag = permissionFlag();
  if (!flag) return { ok: false, refused: true, error: "Cette version de Node n'a pas le modèle de permissions (Node 20+ requis) : exécution refusée par sécurité." };
  code = String(code || "");
  if (!code.trim()) return { ok: false, error: "Code vide." };
  if (code.length > 20000) return { ok: false, error: "Code trop long (20 000 caractères maximum)." };
  const work = mkdtempSync(join(tmpdir(), "orion-run-"));
  const file = join(work, "script.cjs");
  writeFileSync(file, code, "utf8");
  const readDir = dir && existsSync(dir) && statSync(dir).isDirectory() ? resolve(dir) : "";
  const args = [flag, "--allow-fs-read=" + work, ...(readDir ? ["--allow-fs-read=" + readDir] : []), "--max-old-space-size=128", file];
  const env = process.platform === "win32" ? { SystemRoot: process.env.SystemRoot || "C:\\Windows" } : {};
  const t0 = Date.now();
  return await new Promise((done) => {
    let out = "", err = "", killed = false, over = false;
    const child = spawn(process.execPath, args, { cwd: readDir || work, env, stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
    const timer = setTimeout(() => { killed = true; try { child.kill("SIGKILL"); } catch {} }, timeout);
    const take = (which) => (d) => {
      if (out.length + err.length > maxOut) { over = true; try { child.kill("SIGKILL"); } catch {} return; }
      if (which === "o") out += d.toString("utf8"); else err += d.toString("utf8");
    };
    child.stdout.on("data", take("o")); child.stderr.on("data", take("e"));
    const end = (code2, extra = {}) => {
      clearTimeout(timer); try { rmSync(work, { recursive: true, force: true }); } catch {}
      const clean = (t) => t.split(work).join("<tmp>").slice(0, maxOut);
      done({ ok: code2 === 0 && !killed && !over, exitCode: code2, stdout: clean(out), stderr: clean(err), timedOut: killed && !over, truncated: over, ms: Date.now() - t0, ...extra });
    };
    child.on("error", (e) => end(-1, { error: e.message }));
    child.on("close", (c) => end(c));
  });
}

/* ───────────── Plugin Vite ───────────── */
export default function webSearch({ lang = "fr", country = "FR", count = 5, allowPrivate = false } = {}) {
  let key = "", runOn = false, runDir = "";
  const runRoute = async (req, res, next) => {
    const url = new URL(req.url, "http://localhost");
    if (url.pathname !== "/" && url.pathname !== "") return next();
    const send = (code, obj) => { res.statusCode = code; res.setHeader("Content-Type", "application/json; charset=utf-8"); res.end(JSON.stringify(obj)); };
    if (req.method !== "POST") return send(405, { error: "POST uniquement" });
    // Protection contre les pages web tierces : même origine + en-tête personnalisé (impossible sans pré-vérification CORS)
    const origin = req.headers.origin;
    let sameOrigin = true; try { sameOrigin = !origin || new URL(origin).host === req.headers.host; } catch { sameOrigin = false; }
    if (!sameOrigin || req.headers["x-orion-run"] !== "1") return send(403, { error: "Origine refusée." });
    if (!runOn) return send(403, { error: "Exécution de code désactivée. Ajoutez ORION_RUN=1 dans .env puis relancez le serveur." });
    let body = ""; for await (const c of req) { body += c; if (body.length > 40000) return send(413, { error: "Trop gros." }); }
    let code = ""; try { code = JSON.parse(body).code; } catch { return send(400, { error: "JSON invalide." }); }
    try { send(200, await runJs(code, { dir: runDir })); } catch (e) { send(500, { error: String((e && e.message) || e) }); }
  };
  const wrap = (name, fn) => async (req, res, next) => {
    const url = new URL(req.url, "http://localhost");
    if (url.pathname !== "/" && url.pathname !== "") return next();
    const send = (code, obj) => { res.statusCode = code; res.setHeader("Content-Type", "application/json; charset=utf-8"); res.end(JSON.stringify(obj)); };
    if (req.method !== "GET") return send(405, { error: "GET uniquement" });
    const q = (url.searchParams.get("q") || "").trim().slice(0, 1500);
    if (q.length < 2) return send(400, { error: "requête vide" });
    const ck = name + "|" + url.search;
    const hit = cache.get(ck);
    if (hit && Date.now() - hit.t < 600000) return send(200, hit.data);
    try { const out = await fn(q, url, send); if (out) { cache.set(ck, { t: Date.now(), data: out }); send(200, out); } }
    catch (e) { send(500, { error: String((e && e.message) || e) }); }
  };
  const searchOpts = () => ({ key, lang, country, count });
  const search = wrap("search", async (q, url, send) => {
    const r = await searchWeb(q.slice(0, 200), { ...searchOpts(), src: (url.searchParams.get("src") || "auto").toLowerCase() });
    if (!r.results.length) { send(502, { error: "aucune source n'a répondu", details: r.errors }); return null; }
    return { provider: r.provider, results: r.results };
  });
  const context = wrap("context", async (q) => buildContext(q, { searchOpts: searchOpts(), pageOpts: { allowPrivate } }));
  const agent = async (req, res, next) => {
    const url = new URL(req.url, "http://localhost");
    if (url.pathname !== "/" && url.pathname !== "") return next();
    const send = (code, obj) => { res.statusCode = code; res.setHeader("Content-Type", "application/json; charset=utf-8"); res.end(JSON.stringify(obj)); };
    try {
      let q = url.searchParams.get("q") || "";
      if (req.method === "POST") {
        const ch = []; let n = 0;
        for await (const c of req) { n += c.length; if (n > 20000) return send(413, { error: "trop gros" }); ch.push(c); }
        try { const b = JSON.parse(Buffer.concat(ch).toString("utf8") || "{}"); q = b.q || b.query || q; } catch {}
      }
      q = q.trim().slice(0, 1500);
      if (q.length < 2) return send(400, { error: "q manquant" });
      const out = await buildContext(q, { searchOpts: searchOpts(), pageOpts: { allowPrivate } });
      send(200, { ...out, tokensApprox: Math.ceil(String(out.context || "").length / 3.6) });
    } catch (e) { send(500, { error: String((e && e.message) || e) }); }
  };
  return {
    name: "orion-websearch",
    configResolved(cfg) {
      const e = loadEnv(cfg.mode, cfg.root || process.cwd(), "");
      key = e.BRAVE_API_KEY || process.env.BRAVE_API_KEY || "";
      runOn = (e.ORION_RUN || process.env.ORION_RUN) === "1";
      runDir = e.ORION_RUN_DIR || process.env.ORION_RUN_DIR || "";
    },
    configureServer(server) { server.middlewares.use("/__web/search", search); server.middlewares.use("/__web/context", context); server.middlewares.use("/__web/agent", agent); server.middlewares.use("/__run", runRoute); },
    configurePreviewServer(server) { server.middlewares.use("/__web/search", search); server.middlewares.use("/__web/context", context); server.middlewares.use("/__web/agent", agent); server.middlewares.use("/__run", runRoute); },
  };
}
