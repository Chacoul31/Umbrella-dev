

/**
 * Umbrella.jsx — interface Umbrella (ex-Umbrella.html) convertie en React, en un seul fichier.
 *
 * Fusionne :
 *  - Umbrella.html : sidebar (groupes / épingles / recherche), thèmes, réglages, export MD/JSON/PDF,
 *    import JSON, pièces jointes + images, dictée, lecture vocale, édition / régénération,
 *    streaming SSE vers le serveur Flask (/stream, /stop, /capabilities) avec repli hors-ligne.
 *  - src/ (zip) : App.jsx (flux WebGPU : check → téléchargement /__model/download → load → generate),
 *    worker.js (LFM2.5-1.2B-Thinking-ONNX, cache KV, budget de réflexion, prompt « Umbrella »),
 *    Chat.jsx (bloc « raisonnement » repliable), Progress.jsx, icônes, index.css (scrollbar-thin, glass…).
 *
 * Deux moteurs, au choix dans Réglages › Moteur :
 *   "server" → serveur Flask local (par défaut, comme Umbrella.html)
 *   "local"  → modèle ONNX dans le navigateur (WebGPU) via un Web Worker intégré à ce fichier
 *
 * Dépendances npm : react react-dom (uniquement)
 * Librairies marked / DOMPurify / KaTeX / highlight.js : chargées depuis /vendor (local, hors-ligne),
 * avec repli CDN — exactement comme Umbrella.html (voir VENDOR plus bas).
 * Utilisation    : import Umbrella from "./Umbrella.jsx";  <Umbrella />
 */
import React, { useState, useEffect, useRef, useMemo, useCallback } from "react";

/* ════════════════════════════════════════════════════════════
   CONFIGURATION
   ════════════════════════════════════════════════════════════ */
const KEY = "Flash-Umbrella-ai";
// Serveur Flask + SSE. Si le serveur tourne ailleurs : "http://192.168.1.23:5000"
const API_BASE = "";
// Pas de serveur Flask/Python (tout tourne en Node.js) → moteur WebGPU local uniquement.
// Mettre true pour réactiver le moteur « serveur » (/stream, /stop, /capabilities).
const HAS_SERVER = false;
const IDLE_MS = 120000; // coupe seulement si le serveur reste silencieux
// Librairies du worker (il tourne depuis un Blob : pas de résolution npm → URL obligatoires).
// Pour utiliser EXACTEMENT les versions de votre projet : copiez node_modules/onnxruntime-web/dist/ vers public/ort/
// puis mettez ORT_URL = "/ort/".
const ORT_URL = "/ort/";
const TRANSFORMERS_URL = "/transformers/transformers.min.js";
const WEBGPU_OK = typeof navigator !== "undefined" && !!navigator.gpu;
const THEMES = [
  ["or", "Or classique", "#d4af37"],
  ["champagne", "Champagne", "#e8c56a"],
  ["emeraude", "Émeraude", "#3fbf7f"],
  ["saphir", "Saphir", "#5b8def"],
  ["ivoire", "Ivoire (clair)", "#faf6ec"],
  ["bordeaux", "Bordeaux", "linear-gradient(135deg,#3a1219,#d4af37)"],
];
const DEFAULT_SET = { theme: "or", fs: 15.5, width: "780px", anim: "on", tts: "off", web: "off", engine: HAS_SERVER ? "server" : "local" };

/* ── Recherche d'informations (internet → Wikipédia, sinon base de documents locale) ── */
const WIKI_LANG = "fr";            // langue de Wikipédia
const WEB_TIMEOUT = 3000;          // ms : au-delà on bascule sur la base locale
const KB_URL = "/kb/index.json";   // base hors-ligne : [{ "title": "...", "text": "...", "url": "..." }]
const CTX_CHARS = 1800;            // taille maximale du contexte envoyé au modèle

/* ── Worker (ex src/worker.js) : exécuté depuis un Blob, ORIGIN est injecté à l'exécution ── */
const WORKER_SRC = `
// Les librairies sont chargées de façon ASYNCHRONE : le gestionnaire de messages doit exister tout de suite,
// sinon les messages "check"/"load" envoyés pendant le chargement sont perdus (le worker semble figé).
// ORIGIN, ORT_URL et TRANSFORMERS_URL sont injectés par Umbrella.jsx.
let ort, AutoTokenizer, PreTrainedTokenizer, env;
const libsReady = (async () => {
  ort = await import(ORT_URL + "ort.webgpu.min.mjs");
  ({ AutoTokenizer, PreTrainedTokenizer, env } = await import(TRANSFORMERS_URL));
  env.localModelPath = ORIGIN + "/models/";
  env.allowLocalModels = true;
  env.allowRemoteModels = false;
  env.useBrowserCache = false;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = ORT_URL;
  ort.env.webgpu.powerPreference = "high-performance"; // utilise la carte graphique dédiée si elle existe
})();

// ==========================================
// CONFIGURATION LOCALE
// ==========================================

const MODEL_ID = "Umbrella";

const MODEL_PATH =
  ORIGIN + "/models/Umbrella";

const ONNX_PATH = \`\${MODEL_PATH}/onnx/model_q4.onnx\`;
const ONNX_DATA_PATH = \`\${MODEL_PATH}/onnx/model_q4.onnx_data\`;


// ==========================================
// VARIABLES
// ==========================================

let tokenizer = null;
let session = null;
let interrupted = false;

// Valeurs lues dans config.json au chargement (LFM2.5 1.2B : 2048 / 8 / 64 / 3 / EOS=7)
// ATTENTION : HEAD_DIM = hidden_size / num_attention_heads = 2048 / 32 = 64 (et non 256)
let HIDDEN_SIZE = 2048;
let NUM_KV_HEADS = 8;
let HEAD_DIM = 64;
let CONV_L_CACHE = 3;
let EOS_IDS = new Set([7]);

// ==========================================
// RÉGLAGES DE LA RÉFLEXION (<think>)
// ==========================================
// Nombre maximum de tokens que le modèle peut utiliser pour "réfléchir" avant de répondre.
// Au-delà, on referme la réflexion de force et il passe à la réponse.
//   0   = pas de réflexion (réponse presque immédiate)
//   150 = réflexion courte (bon compromis)
//   800 ou plus = réflexion libre, comme dans la démo
const MAX_THINK_TOKENS = 4096;

// Nombre maximum de tokens générés au total (réflexion + réponse)
const MAX_TOKENS = 8192;

// Cache KV gardé sur le GPU (beaucoup plus rapide). Repasser à false si une erreur WebGPU apparaît.
const GPU_CACHE = true;

// ==========================================
// LANGUE DE LA RÉFLEXION
// ==========================================
// Consignes retirées du code : le nom, la langue et les règles se règlent dans chat_template.jinja
// (ou tokenizer_config.json). Mettre du texte ici le ré-ajouterait à chaque prompt.
// 1) Message "system" ajouté par l'application ("" = aucun)
const THINK_LANG_HINT = "";

// 2) Début de réflexion écrit à la place du modèle ("" = le modèle ouvre <think> lui-même)
const THINK_PREFILL = "D'accord, je réfléchis en français.";

// ==========================================
// COMMUNICATION
// ==========================================

function send(status, data = {}) {
  self.postMessage({
    status,
    ...data,
  });
}

// ==========================================
// WEBGPU
// ==========================================

async function check() {
  try {
    if (!navigator.gpu) {
      throw new Error("WebGPU indisponible.");
    }

    const adapter = await navigator.gpu.requestAdapter();

    if (!adapter) {
      throw new Error("Aucun adaptateur WebGPU détecté.");
    }

    send("success", {
      data: "WebGPU disponible",
    });

  } catch (error) {
    send("error", {
      data: error.message,
    });
  }
}

// ==========================================
// INITIALISATION DU CACHE KV
// ==========================================

function initCache() {
  const cache = {};

  for (const name of session.inputNames) {

    if (name.startsWith("past_conv")) {

      cache[name] = new ort.Tensor(
        "float32",
        new Float32Array(HIDDEN_SIZE * CONV_L_CACHE),
        [1, HIDDEN_SIZE, CONV_L_CACHE]
      );

    } else if (name.startsWith("past_key_values")) {

      cache[name] = new ort.Tensor(
        "float32",
        new Float32Array(0),
        [1, NUM_KV_HEADS, 0, HEAD_DIM]
      );

    }
  }

  return cache;
}

// ==========================================
// MISE À JOUR DU CACHE
// ==========================================

function updateCache(cache, outputs) {

  for (const [name, tensor] of Object.entries(outputs)) {

    if (name.startsWith("present_conv")) {

      const newName = name.replace(
        "present_conv",
        "past_conv"
      );

      if (cache[newName] && cache[newName] !== tensor) cache[newName].dispose && cache[newName].dispose();
      cache[newName] = tensor;

    } else if (name.startsWith("present.")) {

      const newName = name.replace(
        "present.",
        "past_key_values."
      );

      if (cache[newName] && cache[newName] !== tensor) cache[newName].dispose && cache[newName].dispose();
      cache[newName] = tensor;
    }
  }
}

// ==========================================
// CHARGEMENT DU MODÈLE
// ==========================================

async function load() {

  send("loading", {
    data: "Lecture de config.json...",
  });

  // Dimensions du cache et token de fin lus dans le vrai config.json du modèle
  const cfgRes = await fetch(\`\${MODEL_PATH}/config.json\`);
  const cfg = await cfgRes.json();
  HIDDEN_SIZE = cfg.hidden_size;
  NUM_KV_HEADS = cfg.num_key_value_heads;
  HEAD_DIM = cfg.head_dim ?? cfg.hidden_size / cfg.num_attention_heads;
  CONV_L_CACHE = cfg.conv_L_cache;
  EOS_IDS = new Set([].concat(cfg.eos_token_id));
  console.log("config:", { HIDDEN_SIZE, NUM_KV_HEADS, HEAD_DIM, CONV_L_CACHE, EOS: [...EOS_IDS] });

  send("loading", {
    data: "Chargement du tokenizer local...",
  });

  // On lit nous-mêmes tokenizer.json / tokenizer_config.json (indépendant de la version de transformers.js
  // et de la résolution des chemins) : si un fichier manque, on le dit clairement.
  async function getJSON(name, optional) {
    const url = MODEL_PATH + "/" + name;
    const r = await fetch(url);
    const text = r.ok ? await r.text() : "";
    try { return JSON.parse(text); }
    catch (e) {
      if (optional) return null;
      throw new Error("Fichier introuvable ou invalide : " + url + " (HTTP " + r.status + "). Vérifiez public/models/" + MODEL_ID + "/" + name);
    }
  }
  const tokenizerJSON = await getJSON("tokenizer.json");
  const tokenizerConfig = await getJSON("tokenizer_config.json");
  if (!tokenizerConfig.chat_template) {
    // Les dépôts récents peuvent mettre le template dans un fichier à part
    const j = await getJSON("chat_template.json", true);
    if (j && j.chat_template) tokenizerConfig.chat_template = j.chat_template;
    else {
      const r = await fetch(MODEL_PATH + "/chat_template.jinja");
      const t = r.ok ? await r.text() : "";
      if (t && !t.trim().startsWith("<")) tokenizerConfig.chat_template = t;
    }
  }
  tokenizer = new PreTrainedTokenizer(tokenizerJSON, tokenizerConfig);

  send("loading", {
    data: "Chargement des données. Veuillez patienter un moment cela prendra 1 à 2 min...",
  });

  session = await ort.InferenceSession.create(
    ONNX_PATH,
    {
      executionProviders: ["webgpu"],

      // VITESSE : garde les sorties (cache KV) sur le GPU entre deux tokens au lieu de les
      // télécharger vers le CPU puis de les renvoyer à chaque token. Mettre GPU_CACHE = false pour désactiver.
      ...(GPU_CACHE ? { preferredOutputLocation: "gpu-buffer" } : {}),

      externalData: [
        {
          path: "model_q4.onnx_data",
          data: ONNX_DATA_PATH,
        },
      ],
    }
  );

  send("loading", {
    data: "Préparation du modèle...",
  });

  // Vérification des entrées
  console.log("ONNX inputs:", session.inputNames);
  console.log("ONNX outputs:", session.outputNames);

  // Vérification des poids
  if (!session.inputNames.includes("input_ids")) {
    throw new Error("Entrée input_ids introuvable.");
  }

  send("ready", {
    data: "Modèle local prêt.",
  });
}

// ==========================================
// ARGMAX
// ==========================================

function argmax(data, start, length) {

  let maxIndex = 0;
  let maxValue = -Infinity;

  for (let i = 0; i < length; i++) {

    const value = data[start + i];

    if (value > maxValue) {
      maxValue = value;
      maxIndex = i;
    }
  }

  return maxIndex;
}

// ==========================================
// GÉNÉRATION
// ==========================================

async function generate({ messages, mode, maxTokens }) {

  // mode "decide" : courte génération SANS réflexion (le modèle choisit s'il doit chercher sur le web)
  const decide = mode === "decide";
  // mode "direct" : réponse sans réflexion (quand les sources sont déjà fournies, réfléchir ne sert qu'à recopier la consigne)
  const direct = mode === "direct";

  if (!session || !tokenizer) {
    throw new Error("Le modèle n'est pas chargé.");
  }

  interrupted = false;

  send("start");

  // Préparation du prompt
  // On renvoie au modèle seulement la RÉPONSE des anciens tours, sans leur réflexion
  // (le modèle de chat ne retire la réflexion que s'il y trouve "</think>", ce qui n'est pas sûr).
  // App.jsx enregistre answerIndex = position où commence la réponse dans le texte.
  const cleanedMessages = messages.map((m) => {
    if (m.role !== "assistant") {
      return { role: m.role, content: m.content };
    }

    let content = m.content ?? "";

    if (typeof m.answerIndex === "number") {
      content = content.slice(m.answerIndex);
    }

    // Reste éventuel de balise : on garde ce qui suit le dernier </think>
    content = content.replace(/^[\\s\\S]*<\\/think>/, "").trim();

    return { role: m.role, content };
  });

  const chatMessages = !decide && THINK_LANG_HINT
    ? [{ role: "system", content: THINK_LANG_HINT }, ...cleanedMessages]
    : cleanedMessages;

  let prompt = tokenizer.apply_chat_template(
    chatMessages,
    {
      add_generation_prompt: true,
      tokenize: false,
    }
  );

  // Début de réflexion en français : on ouvre <think> nous-mêmes et on écrit la 1re phrase
  const prefillThinking = !decide && !direct && !!THINK_PREFILL && MAX_THINK_TOKENS > 0;

  if (decide || direct) {
    // réflexion vide : le modèle répond tout de suite
    prompt = prompt.replace(/<think>\\s*$/, "").replace(/\\s+$/, "") + "\\n<think>\\n\\n</think>\\n\\n";
  } else if (prefillThinking) {
    if (!/<think>\\s*$/.test(prompt)) prompt += "<think>";
    prompt = prompt.replace(/\\s+$/, "") + "\\n" + THINK_PREFILL;
  }

  // add_special_tokens:false : le modèle de chat ajoute déjà le token de début (sinon il est doublé)
  const inputIds = Array.from(
    tokenizer.encode(prompt, { add_special_tokens: false })
  );

  const generatedTokens = [];

  const cache = initCache();

  let curLen = inputIds.length;

  let ids = inputIds;

  const startTime = performance.now();

  // Identifiants de <think> et </think> (comme dans la démo officielle)
  const [START_THINK_ID, END_THINK_ID] = tokenizer.encode(
    "<think></think>",
    { add_special_tokens: false }
  );

  // "thinking" entre <think> et </think> (déjà dans la réflexion si on a écrit le début)
  let state = prefillThinking ? "thinking" : "answering";
  let thinkTokens = 0;
  let forceClose = false;

  // Texte déjà envoyé à l'interface (pour n'envoyer que la suite, sans couper les emojis)
  let sentText = "";

  // Affiche le début de réflexion écrit à la place du modèle
  if (prefillThinking) {
    send("update", {
      output: THINK_PREFILL,
      tps: 0,
      numTokens: 0,
      state,
    });
  }

  // ========================================
  // BOUCLE AUTORÉGRESSIVE
  // ========================================

  for (let step = 0; step < (decide ? (maxTokens || 40) : (maxTokens || MAX_TOKENS)); step++) {

    if (interrupted) break;

    const inputTensor = new ort.Tensor(
      "int64",
      new BigInt64Array(ids.map(BigInt)),
      [1, ids.length]
    );

    const attentionMask = new ort.Tensor(
      "int64",
      new BigInt64Array(curLen).fill(1n),
      [1, curLen]
    );

    const feeds = {
      input_ids: inputTensor,
      attention_mask: attentionMask,
      ...cache,
    };

    // Certains exports demandent position_ids (positions des tokens courants)
    if (session.inputNames.includes("position_ids")) {
      const n = ids.length;
      const pos = new BigInt64Array(n);
      for (let i = 0; i < n; i++) pos[i] = BigInt(curLen - n + i);
      feeds.position_ids = new ort.Tensor("int64", pos, [1, n]);
    }

    const outputs = await session.run(feeds);

    // Extraction des logits
    const logits = outputs.logits;

    // Ce code lit des float32 (format q4). En q4f16 les logits peuvent être en float16 : argmax serait faux.
    if (logits.type !== "float32") {
      throw new Error(
        "Logits en " + logits.type + " : utilise model_q4 (float32) avec ce worker."
      );
    }

    const vocabSize = logits.dims[2];

    const start =
      (logits.dims[1] - 1) * vocabSize;

    const logitsData = await logits.getData(); // fonctionne que le tenseur soit sur CPU ou GPU
    logits.dispose && logits.dispose();

    let nextToken = argmax(
      logitsData,
      start,
      vocabSize
    );

    // Budget de réflexion épuisé : on remplace le token choisi par </think>
    // pour que le modèle arrête de réfléchir et réponde.
    // On ne coupe pas en plein milieu d'une phrase (sinon le modèle continue de réfléchir dans la zone de réponse) :
    // une fois le budget atteint, on laisse finir la phrase (60 tokens de grâce maximum), puis on ferme </think>.
    if (state === "thinking" && nextToken !== END_THINK_ID) {
      if (forceClose) {
        nextToken = END_THINK_ID;
      } else if (thinkTokens >= MAX_THINK_TOKENS) {
        const piece = tokenizer.decode([nextToken]);
        if (/[.!?\\n]\\s*$/.test(piece) || thinkTokens >= MAX_THINK_TOKENS + 60) forceClose = true; // fermeture au prochain token
      }
    }

    // Suivi de l'état réflexion / réponse
    if (nextToken === START_THINK_ID) {
      state = "thinking";
      // Pas de réflexion du tout : on referme tout de suite
      if (MAX_THINK_TOKENS === 0) thinkTokens = 0;
    } else if (nextToken === END_THINK_ID) {
      state = "answering";
    } else if (state === "thinking") {
      thinkTokens++;
    }

    generatedTokens.push(nextToken);

    // Arrêt sur EOS
    if (EOS_IDS.has(nextToken)) {
      for (const t of Object.values(outputs)) t.dispose && t.dispose();
      break;
    }

    // Mise à jour du cache
    updateCache(cache, outputs);

    // Décodage progressif : on décode TOUS les tokens générés et on n'envoie que la suite.
    // Un emoji ou une lettre accentuée peut être coupé entre deux tokens : tant que le texte
    // finit par le caractère de remplacement " ", on attend le token suivant pour l'envoyer.
    const fullText = tokenizer.decode(
      generatedTokens,
      {
        skip_special_tokens: true,
      }
    );

    let fragment = "";

    if (fullText.endsWith("\\ufffd")) {
      fragment = ""; // caractère incomplet : on attend la suite
    } else if (fullText.startsWith(sentText)) {
      fragment = fullText.slice(sentText.length);
      sentText = fullText;
    } else {
      // Le début du texte a changé (nettoyage d'espaces du tokenizer) : on décode ce token seul
      fragment = tokenizer.decode([nextToken], { skip_special_tokens: true });
      sentText = fullText;
    }

    if (fragment) {

      const elapsed =
        (performance.now() - startTime) / 1000;

      const tps =
        generatedTokens.length / Math.max(elapsed, 0.001);

      send("update", {
        output: fragment,
        tps,
        numTokens: generatedTokens.length,
        state,
      });
    }

    // Token suivant
    ids = [nextToken];

    curLen++;
  }

  // ========================================
  // RÉSULTAT FINAL
  // ========================================

  const decoded = tokenizer.decode(
    generatedTokens,
    {
      skip_special_tokens: true,
    }
  );

  for (const t of Object.values(cache)) t.dispose && t.dispose(); // libère la mémoire GPU

  send("complete", {
    output: decoded,
    interrupted,
  });
}

// ==========================================
// MESSAGES DEPUIS REACT
// ==========================================

self.addEventListener("message", async (event) => {

  const { type, data } = event.data;

  try {

    try { await libsReady; }
    catch (e) {
      throw new Error("Impossible de charger onnxruntime-web / transformers.js (" + (e && e.message || e) + "). Vérifiez ORT_URL / TRANSFORMERS_URL en haut de Umbrella.jsx et la connexion.");
    }

    switch (type) {

      case "check":
        await check();
        break;

      case "load":
        await load();
        break;

      case "generate":
        await generate(data);
        break;

      case "interrupt":
        interrupted = true;
        break;

      case "reset":
        interrupted = true;
        break;

    }

  } catch (error) {

    console.error(error);

    send("error", {
      data: error.message,
    });

  }
});`;

/* ════════════════════════════════════════════════════════════
   OUTILS
   ════════════════════════════════════════════════════════════ */
const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const hh = () => new Date().toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

function formatBytes(size) {
  const i = size == 0 ? 0 : Math.floor(Math.log(size) / Math.log(1024));
  return +(size / Math.pow(1024, i)).toFixed(2) * 1 + ["B", "kB", "MB", "GB", "TB"][i];
}

function loadState() {
  const st = { convos: {}, active: null, username: "", set: { ...DEFAULT_SET } };
  try {
    const d = JSON.parse(localStorage.getItem(KEY) || "null");
    if (d) {
      if (d.convos) st.convos = d.convos;
      if (d.active) st.active = d.active;
      if (d.username) st.username = d.username;
      if (d.set) Object.assign(st.set, d.set);
    }
  } catch (e) {}
  const ids = Object.keys(st.convos);
  if (!ids.length) {
    const id = uid();
    st.convos[id] = { id, title: "Nouvelle conversation", created: Date.now(), msgs: [], draft: "" };
    st.active = id;
  } else if (!st.convos[st.active]) st.active = ids[0];
  return st;
}

/* ── Markdown sécurisé + maths KaTeX + code coloré (ex Chat.jsx : marked + DOMPurify) ── */
/* ── Librairies front : /vendor (local) puis CDN en repli (même logique qu'Umbrella.html) ── */
const CDN = "https://cdn.jsdelivr.net/npm/";
const VENDOR = [
  ["css", "vendor/katex.min.css", CDN + "katex@0.16.9/dist/katex.min.css"],
  ["css", "vendor/atom-one-dark.min.css", CDN + "@highlightjs/cdn-assets@11.9.0/styles/atom-one-dark.min.css"],
  ["js", "vendor/marked.min.js", CDN + "marked/marked.min.js", () => window.marked],
  ["js", "vendor/purify.min.js", CDN + "dompurify/dist/purify.min.js", () => window.DOMPurify],
  ["js", "vendor/katex.min.js", CDN + "katex@0.16.9/dist/katex.min.js", () => window.katex],
  ["js", "vendor/math.min.js", CDN + "mathjs@13.2.0/lib/browser/math.js", () => window.math],
  ["js", "vendor/highlight.min.js", CDN + "@highlightjs/cdn-assets@11.9.0/highlight.min.js", () => window.hljs],
];
function loadOne(kind, local, cdn) {
  const add = (url) => new Promise((ok, ko) => {
    const el = document.createElement(kind === "css" ? "link" : "script");
    if (kind === "css") { el.rel = "stylesheet"; el.href = url; } else { el.src = url; }
    el.onload = ok; el.onerror = () => { el.remove(); ko(); };
    document.head.appendChild(el);
  });
  return add(local).catch(() => add(cdn)).catch(() => {});
}
let vendorPromise = null;
const loadVendor = () => (vendorPromise ||= Promise.all(VENDOR.map(([k, l, c, g]) => (g && g()) ? 0 : loadOne(k, l, c))));
let _marked = null;
function getMarked() {
  if (_marked || !window.marked) return _marked;
  const M = window.marked.Marked; // marked ≥ 5 ; sinon on retombe sur l'instance globale
  const opts = {
    breaks: true,
    gfm: true,
    renderer: {
      code(a, b) {
        const text = typeof a === "object" ? a.text : a;
        const lang = ((typeof a === "object" ? a.lang : b) || "").trim().split(/\s+/)[0];
        const hljs = window.hljs;
        let html;
        try {
          html = hljs && lang && hljs.getLanguage(lang) ? hljs.highlight(text, { language: lang }).value : esc(text);
        } catch (e) {
          html = esc(text);
        }
        const runnable = /^(js|javascript|node|mjs|cjs)$/i.test(lang);
        const pre = `<pre class="${lang ? "has-lang" : ""}">${lang ? `<span class="lang">${esc(lang)}</span>` : ""}${runnable ? `<button class="runner" type="button" title="Exécuter ce code dans un bac à sable Node (serveur local)">▶ Exécuter</button>` : ""}<button class="copier" type="button">Copier</button><code class="hljs${lang ? " language-" + esc(lang) : ""}">${html}</code></pre>`;
        return runnable ? `<div class="runbox">${pre}<div class="run-out" hidden></div></div>` : pre;
      },
    },
  };
  if (M) _marked = new M(opts);
  else { window.marked.use(opts); _marked = window.marked; }
  return _marked;
}
const CODE_RE = /```[\s\S]*?(?:```|$)|`[^`\n]+`/g;
const MATH_RE = /\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$[^\n$]+?\$/g;
function renderMath(m) {
  let d = false, t;
  if (m.startsWith("$$")) { d = true; t = m.slice(2, -2); }
  else if (m.startsWith("\\[")) { d = true; t = m.slice(2, -2); }
  else if (m.startsWith("\\(")) t = m.slice(2, -2);
  else t = m.slice(1, -1);
  try { return window.katex.renderToString(t, { displayMode: d, throwOnError: false }); } catch (e) { return esc(m); }
}
function md(src) {
  const codes = [], maths = [];
  let s = String(src).replace(CODE_RE, (m) => { codes.push(m); return "ZZCODE" + (codes.length - 1) + "ZZ"; });
  s = s.replace(MATH_RE, (m) => { maths.push(m); return "ZZMATH" + (maths.length - 1) + "ZZ"; });
  s = s.replace(/ZZCODE(\d+)ZZ/g, (_, i) => codes[+i]);
  const mk = getMarked();
  if (!mk || !window.DOMPurify) return esc(src).replace(/\n/g, "<br>"); // libs absentes : texte brut
  const html = window.DOMPurify.sanitize(mk.parse(s), { ADD_ATTR: ["target"] });
  return html.replace(/ZZMATH(\d+)ZZ/g, (_, i) => renderMath(maths[+i]));
}

/* ── Outils : calcul exact (mathjs), Wikipédia, base de documents locale ── */
const norm = (t) => String(t).toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
const sleepAbort = (ms) => { const c = new AbortController(); setTimeout(() => c.abort(), ms); return c; };

function mathTry(text) {
  let e = String(text).trim().replace(/^(calcule|calculer|calcul|combien (?:fait|font|vaut|valent)|résous|resous|donne[- ]moi)\s*:?\s*/i, "")
    .replace(/[?=\s]+$/g, "")
    .replace(/(\d)[\s\u00a0\u202f](?=\d{3}(?!\d))/g, "$1")   // "48 237" → "48237" (séparateur de milliers)
    .replace(/(\d)[\s\u00a0\u202f](?=\d{3}(?!\d))/g, "$1")
    .replace(/×|x(?=\s*\d)/gi, "*").replace(/÷/g, "/").replace(/(\d),(\d)/g, "$1.$2");
  if (e.length < 3 || e.length > 90 || !/\d/.test(e) || !/[-+*\/^%!]|sqrt|sin|cos|tan|log|ln|derivative|simplify/i.test(e)) return null;
  if (/[a-z]{3,}/i.test(e.replace(/sqrt|sin|cos|tan|log|ln|exp|abs|derivative|simplify|pi/gi, ""))) return null;
  try {
    const M = window.math;
    let r;
    if (M) r = M.evaluate(e);
    else if (/^[\d\s+\-*/().%^]+$/.test(e)) r = Function('"use strict";return (' + e.replace(/\^/g, "**") + ")")(); // repli sans mathjs
    else return null;
    if (r === undefined || r === null || typeof r === "function") return null;
    const num = typeof r === "number" ? r : (r && typeof r.valueOf() === "number" ? r.valueOf() : null);
    if (num !== null && !isFinite(num)) return null;
    const result = num !== null ? num.toLocaleString("fr-FR", { maximumFractionDigits: 10 }) : (M ? M.format(r, { precision: 12 }) : String(r));
    return { expr: e, result };
  } catch (err) { return null; }
}

const WH = /^(?:qui (?:est|était|a)|qu'?est[- ]ce (?:que|qu')|c'?est quoi|c'?est qui|que sais[- ]tu de|parle[- ]moi de|explique(?:[- ]moi)?|définition de|definis|dis[- ]moi (?:ce qu'?est|qui est)|quelle? (?:est|sont) (?:la|le|les|l')|où (?:est|se trouve)|quand (?:est|a)|combien (?:de|d')|pourquoi)\s*/i;
const FORCE = /\b(?:cherche|recherche|regarde|vérifie|verifie|trouve)[^.?!]{0,30}\b(?:web|internet|en ligne|google|wikip[ée]dia)\b/i;
const STOP = new Set("qui est était sont les des une que quel quelle quels quelles dans pour avec sur par est-ce actuel actuelle actuels actuellement aujourd'hui aujourd hui dernier derniere dernière cherche recherche web internet ligne moi sais tu peux".split(" "));
const keywords = (t) => [...new Set(norm(t).split(/[^a-z0-9]+/).filter((w) => w.length > 3 && !STOP.has(w)))];
const FRESH = /\b(actuel|actuelle|actuellement|aujourd'?\s?hui|dernier|derniere|dernière|récent|recent|en ce moment|nouveau)\b/i;
/* Si la question demande un rôle (maire, député…) qui n'apparaît dans aucun extrait, inutile de solliciter le modèle */
const ROLES = ["maire", "depute", "senateur", "president", "ministre", "gouverneur", "prefet", "directeur", "recteur", "capitale", "fondateur"];
function missingRole(question, ctxText) {
  const q = norm(question), c = norm(ctxText);
  return ROLES.find((r) => new RegExp("\\b" + r).test(q) && !new RegExp("\\b" + r).test(c)) || null;
}

/* Questions de fonction (PDG, maire, député…) : le petit modèle inverse facilement les rôles (ex. PDG / présidente).
   On cite donc directement la phrase de la source qui contient la fonction, sans la faire réécrire. */
const ROLE_RES = [/(?:\bpdg\b|\bp-dg\b|\bceo\b|directeur g[ée]n[ée]ral|pr[ée]sident[- ]directeur)/i, /\bmaire\b/i, /\bd[ée]put[ée]/i, /\bs[ée]nateur/i, /\bministre/i, /\bgouverneur/i, /\bpr[ée]fet/i, /\brecteur/i, /\bpr[ée]sident/i, /\bfondat/i, /\bcapitale/i];
function roleQuote(question, ctxText) {
  const re = ROLE_RES.find((r) => r.test(question));
  if (!re) return null;
  const ents = [...question.matchAll(/(?:^|[\s'’])([A-ZÀ-Ý][\wÀ-ÿ-]{2,})/g)].map((m) => norm(m[1])).filter((w) => !STOP.has(w));
  const sents = []; let head = "";
  for (const line of String(ctxText).split("\n")) {
    if (/^\[\d+\]/.test(line)) { head = line; continue; }
    for (const x of line.split(/(?<=[.!?])\s+/)) if (x.trim().length > 25) sents.push({ t: x.trim(), head });
  }
  const hit = sents.filter((x) => re.test(x.t) && (!ents.length || ents.some((e) => norm(x.t + " " + x.head).includes(e)))).map((x) => x.t);
  return hit.length ? hit.slice(0, 2).map((x) => x.slice(0, 320)) : null;
}

/* Checkpoint de conversation : le modèle (petite mémoire) ne voit que les derniers messages ; pour le reste on garde,
   mot pour mot, ce que l'utilisateur a demandé (6 dernières demandes) et le dernier bloc de code. Aucun résumé généré. */
function makeCheckpoint(old) {
  const asks = old.filter((m) => m.role === "user").map((m) => String(m.content || "").replace(/\s+/g, " ").trim()).filter(Boolean).slice(-6)
    .map((t) => "- " + (t.length > 160 ? t.slice(0, 160) + "…" : t));
  let code = "";
  for (let i = old.length - 1; i >= 0 && !code; i--) {
    const mm = [...String(old[i].content || "").matchAll(/```[^\n]*\n([\s\S]*?)```/g)];
    if (mm.length) code = mm[mm.length - 1][1].trim().slice(0, 1200);
  }
  let out = asks.length ? "Demandes précédentes :\n" + asks.join("\n") : "";
  if (code) out += (out ? "\n" : "") + "Dernier code échangé :\n```\n" + code + "\n```";
  return out.slice(0, 1800);
}

/* ═══ Mémoire durable : faits que l'utilisateur demande EXPLICITEMENT de retenir ═══
   Un espace par utilisateur (« local » pour l'interface, « tg:<id> » pour chaque conversation Telegram).
   Stockée dans le navigateur ; pas d'embeddings : recherche par mots-clés (quelques centaines de faits courts). */
const MEM_KEY = "Umbrella.mem.v1", MEM_MAX = 300;
function memRead() { try { const o = JSON.parse(localStorage.getItem(MEM_KEY) || "{}"); return o && typeof o === "object" ? o : {}; } catch (e) { return {}; } }
function memWrite(o) { try { localStorage.setItem(MEM_KEY, JSON.stringify(o)); return true; } catch (e) { return false; } }
const memFacts = (ns) => memRead()[ns] || [];
const MEM_NEG = /(?:\bne\b|\bn'|\bpas\b|\bjamais\b|\bplus\b|d[ée]teste|\bhais\b|\bsans\b)/i;
const memToks = (t) => [...new Set(norm(t).split(/[^a-z0-9]+/).filter((w) => w.length > 2 && !STOP.has(w)))];
function memAdd(ns, text, cat) {
  const all = memRead(); const list = all[ns] || [];
  const tk = memToks(text); let status = "noté";
  for (let i = 0; i < list.length; i++) {
    const ot = memToks(list[i].text);
    const jac = tk.filter((w) => ot.includes(w)).length / (new Set([...tk, ...ot]).size || 1);
    if (jac >= 0.6) {
      if (MEM_NEG.test(list[i].text) === MEM_NEG.test(text)) { list[i].ts = Date.now(); all[ns] = list; memWrite(all); return { status: "déjà connu" }; }
      list.splice(i, 1); status = "remplacé"; break; // information contraire : la nouvelle remplace l'ancienne
    }
  }
  list.push({ id: Math.random().toString(36).slice(2, 9), text, cat, ts: Date.now(), uses: 0 });
  while (list.length > MEM_MAX) { // plein : on retire d'abord les notes les moins utilisées (jamais le nom ni les instructions)
    const c = list.map((f, i) => ({ f, i })).filter((x) => x.f.cat === "note").sort((a, b) => a.f.uses - b.f.uses || a.f.ts - b.f.ts)[0];
    list.splice(c ? c.i : 0, 1);
  }
  all[ns] = list; memWrite(all);
  return { status };
}
function memRemove(ns, ids) { const all = memRead(); all[ns] = (all[ns] || []).filter((f) => !ids.includes(f.id)); memWrite(all); }
function memUse(ns, ids) { const all = memRead(); (all[ns] || []).forEach((f) => { if (ids.includes(f.id)) f.uses = (f.uses || 0) + 1; }); memWrite(all); }
const memCap = (t) => t.trim().replace(/\s+/g, " ").replace(/[.!\s]+$/, "").slice(0, 300);
/* Apprentissage : uniquement sur demande explicite, jamais depuis une question */
function memExtract(text) {
  const t = String(text || "").trim();
  if (t.length < 8 || t.length > 400) return null;
  const NAME = "([\\p{L}][\\p{L}'’ -]{1,30}?)(?=[,.!;]|\\s+et\\s|\\s*$)";
  let m = new RegExp("\\b(?:je m['’]appelle|appelle[- ]moi|mon (?:nom|pr[ée]nom) est)\\s+" + NAME, "iu").exec(t);
  if (m) return { text: "Nom de l'utilisateur : " + memCap(m[1]), cat: "name", name: memCap(m[1]) };
  if (/\?\s*$/.test(t)) return null;
  m = /^(?:s'il (?:te|vous) pla[iî]t[, ]+)?(?:retiens|souviens[- ]toi|rappelle[- ]toi|n['’]oublie pas|m[ée]morise|note)\s+(?:bien\s+)?(?:que|qu['’])\s*(.{4,300})$/is.exec(t);
  if (m) return { text: "L'utilisateur a dit : « " + memCap(m[1]) + " »", cat: "note" };
  m = /^(?:[àa] partir de maintenant|d[ée]sormais|dor[ée]navant)[, ]+(.{4,300})$/is.exec(t);
  if (m) return { text: "Instruction de l'utilisateur : « " + memCap(m[1]) + " »", cat: "instruction" };
  return null;
}
/* Oubli : « oublie que … », « oublie tout », « efface ta mémoire » (volontairement strict : pas de « supprime » seul) */
function memForgetCmd(text) {
  const t = String(text || "").trim();
  if (/^(?:oublie tout|(?:efface|vide|supprime)\s+(?:toute\s+)?ta m[ée]moire)\s*[.!]?$/i.test(t)) return { all: true };
  const m = /^oublie\s+(?:que\s+|qu['’])?(.{2,200})$/is.exec(t);
  return m ? { q: m[1] } : null;
}
function memForget(ns, q) {
  const qt = memToks(q); if (!qt.length) return -1;
  const ids = memFacts(ns).filter((f) => { const ft = memToks(f.text); return qt.every((w) => ft.includes(w)); }).map((f) => f.id);
  if (ids.length) memRemove(ns, ids);
  return ids.length;
}
/* Faits à injecter : nom + instructions toujours (3 max) ; le reste seulement s'il partage des mots avec la question ; 400 caractères max */
function memSelect(ns, query) {
  const list = memFacts(ns); if (!list.length) return [];
  const q = memToks(query);
  const always = list.filter((f) => f.cat === "name" || f.cat === "instruction").slice(0, 3);
  const byQ = list.filter((f) => !always.includes(f)).map((f) => { const ft = memToks(f.text); return { f, s: q.filter((w) => ft.includes(w)).length }; })
    .filter((x) => x.s > 0).sort((a, b) => b.s - a.s || b.f.ts - a.f.ts).slice(0, 3).map((x) => x.f);
  const keep = []; let total = 0;
  for (const f of [...always, ...byQ]) { if (total + f.text.length > 400) break; keep.push(f); total += f.text.length; }
  return keep;
}
const memBlock = (facts) => "Informations connues sur l'utilisateur :\n" + facts.map((f) => "- " + f.text).join("\n") + "\n---";
/* Rappel d'anciennes conversations (interface locale uniquement) : sur « tu te souviens… », « on a parlé de… » */
const MEM_RECALL_RE = /\b(?:tu te souviens|te souviens[- ]tu|souviens[- ]tu|on a parl[ée]|nous avons parl[ée]|on avait parl[ée]|la derni[èe]re fois|tu m['’]avais (?:dit|dis|donn[ée]|[ée]crit)|je t['’]avais (?:dit|dis|demand[ée]|parl[ée])|rappelle[- ]moi ce que)\b/i;
function memRecall(convos, curId, query) {
  if (!MEM_RECALL_RE.test(query)) return "";
  const q = memToks(query.replace(MEM_RECALL_RE, " ")); if (!q.length) return "";
  const hits = [];
  for (const cv of Object.values(convos || {})) {
    if (!cv || cv.id === curId || String(cv.id).startsWith("telegram:")) continue;
    const ms = cv.msgs || [];
    for (let i = 0; i < ms.length; i++) {
      if (ms[i].role !== "user") continue;
      const nx = ms[i + 1] && ms[i + 1].role !== "user" ? ms[i + 1] : null;
      const tk = memToks(ms[i].c + " " + (nx ? nx.c : ""));
      const sc = q.filter((w) => tk.includes(w)).length;
      if (sc > 0) hits.push({ sc, t: cv.created || 0, title: cv.title || "", u: String(ms[i].c), a: nx ? String(nx.c) : "" });
    }
  }
  hits.sort((a, b) => b.sc - a.sc || b.t - a.t);
  const cut = (x, n) => x.replace(/\s+/g, " ").slice(0, n) + (x.length > n ? "…" : "");
  const top = hits.slice(0, 3);
  return top.length ? "Extraits d'anciennes conversations :\n" + top.map((h) => "- (« " + cut(h.title, 40) + " ») Vous : « " + cut(h.u, 160) + " »" + (h.a ? " → Réponse : « " + cut(h.a, 200) + " »" : "")).join("\n") + "\n---" : "";
}

/* ── Algèbre linéaire exacte (encapsulée : aucun nom global ajouté) ── */
const linAlgSolve = (() => {
/* Algèbre linéaire exacte : endomorphisme f(x,y,z)=(…) → noyau, image, rang, polynôme caractéristique,
   valeurs/vecteurs propres, diagonalisation, matrice de passage, Aⁿ. Arithmétique rationnelle (BigInt) : aucun arrondi. ═══ */
const gcdB = (a, b) => { a = a < 0n ? -a : a; b = b < 0n ? -b : b; while (b) [a, b] = [b, a % b]; return a; };
const Q = (n, d = 1n) => { n = BigInt(n); d = BigInt(d); if (d < 0n) { n = -n; d = -d; } const g = gcdB(n, d) || 1n; return { n: n / g, d: d / g }; };
const Q0 = Q(0), Q1 = Q(1);
const qa = (a, b) => Q(a.n * b.d + b.n * a.d, a.d * b.d), qs = (a, b) => Q(a.n * b.d - b.n * a.d, a.d * b.d);
const qm = (a, b) => Q(a.n * b.n, a.d * b.d), qd = (a, b) => Q(a.n * b.d, a.d * b.n);
const qz = (a) => a.n === 0n, qeq = (a, b) => a.n === b.n && a.d === b.d, qneg = (a) => Q(-a.n, a.d);
const qtex = (a) => (a.d === 1n ? String(a.n) : (a.n < 0n ? "-" : "") + "\\frac{" + (a.n < 0n ? -a.n : a.n) + "}{" + a.d + "}");
const qstr = (a) => (a.d === 1n ? String(a.n) : a.n + "/" + a.d);
const mI = (n) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? Q1 : Q0)));
const mMul = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, v, k) => qa(s, qm(v, B[k][j])), Q0)));
const mT = (A) => A[0].map((_, j) => A.map((r) => r[j]));
const mEq = (A, B) => A.length === B.length && A.every((r, i) => r.every((v, j) => qeq(v, B[i][j])));
const mTex = (A) => "\\begin{pmatrix}" + A.map((r) => r.map(qtex).join(" & ")).join(" \\\\ ") + "\\end{pmatrix}";
const vTex = (v) => "\\begin{pmatrix}" + v.map(qtex).join(" \\\\ ") + "\\end{pmatrix}";
function rref(M) {
  const A = M.map((r) => r.slice()); const piv = []; let r = 0;
  for (let c = 0; c < A[0].length && r < A.length; c++) {
    let p = -1; for (let i = r; i < A.length; i++) if (!qz(A[i][c])) { p = i; break; }
    if (p < 0) continue;
    [A[r], A[p]] = [A[p], A[r]];
    const inv = qd(Q1, A[r][c]); A[r] = A[r].map((v) => qm(v, inv));
    for (let i = 0; i < A.length; i++) if (i !== r && !qz(A[i][c])) { const f = A[i][c]; A[i] = A[i].map((v, j) => qs(v, qm(f, A[r][j]))); }
    piv.push(c); r++;
  }
  return { R: A, piv };
}
function nullspace(M) {
  const { R, piv } = rref(M); const n = M[0].length; const out = [];
  for (let f = 0; f < n; f++) {
    if (piv.includes(f)) continue;
    const v = Array(n).fill(Q0); v[f] = Q1; piv.forEach((pc, i) => { v[pc] = qneg(R[i][f]); }); out.push(v);
  }
  return out;
}
function mInv(M) {
  const n = M.length; const aug = M.map((r, i) => [...r, ...mI(n)[i]]); const { R, piv } = rref(aug);
  if (piv.slice(0, n).join() !== [...Array(n).keys()].join()) return null;
  return R.map((r) => r.slice(n));
}
function det(M) {
  const A = M.map((r) => r.slice()); const n = A.length; let d = Q1;
  for (let c = 0; c < n; c++) {
    let p = -1; for (let i = c; i < n; i++) if (!qz(A[i][c])) { p = i; break; }
    if (p < 0) return Q0;
    if (p !== c) { [A[c], A[p]] = [A[p], A[c]]; d = qneg(d); }
    d = qm(d, A[c][c]);
    for (let i = c + 1; i < n; i++) { const f = qd(A[i][c], A[c][c]); A[i] = A[i].map((v, j) => qs(v, qm(f, A[c][j]))); }
  }
  return d;
}
/* det(XI − A) par Faddeev–LeVerrier : coefficients du plus bas au plus haut degré */
function charPoly(A) {
  const n = A.length; const c = Array(n + 1).fill(Q0); c[n] = Q1; let Mk = A.map((r) => r.map(() => Q0));
  for (let k = 1; k <= n; k++) {
    Mk = mMul(A, Mk).map((r, i) => r.map((v, j) => (i === j ? qa(v, c[n - k + 1]) : v)));
    const tr = mMul(A, Mk).reduce((s, r, i) => qa(s, r[i]), Q0);
    c[n - k] = qneg(qd(tr, Q(k)));
  }
  return c;
}
const lcmB = (a, b) => (a / gcdB(a, b)) * b;
const intVec = (v) => { const L = v.reduce((l, c) => lcmB(l, c.d), 1n); let w = v.map((c) => Q(c.n * (L / c.d))); const g = w.reduce((x, c) => gcdB(x, c.n), 0n) || 1n; w = w.map((c) => Q(c.n / g)); return w; };
function divisors(nn) { const r = []; for (let i = 1n; i * i <= nn; i++) if (nn % i === 0n) { r.push(i); if (i * i !== nn) r.push(nn / i); } return r; }
/* racines rationnelles (théorème des racines rationnelles) avec multiplicités ; reste = facteur non résolu */
function ratRoots(co) {
  let p = co.slice(); const roots = [];
  const trim = () => { while (p.length > 1 && qz(p[p.length - 1])) p.pop(); };
  trim();
  let z = 0; while (p.length > 1 && qz(p[0])) { p.shift(); z++; }
  if (z) roots.push({ r: Q0, m: z });
  for (;;) {
    if (p.length <= 1) break;
    const L = p.reduce((l, c) => lcmB(l, c.d), 1n); const ints = p.map((c) => c.n * (L / c.d));
    const a0 = ints[0] < 0n ? -ints[0] : ints[0], an = ints[ints.length - 1] < 0n ? -ints[ints.length - 1] : ints[ints.length - 1];
    if (a0 > 10n ** 9n || an > 10n ** 9n) break;
    let found = null;
    outer: for (const pp of divisors(a0)) for (const qq of divisors(an)) for (const sg of [1n, -1n]) {
      const r = Q(sg * pp, qq); let v = Q0; for (let i = p.length - 1; i >= 0; i--) v = qa(qm(v, r), p[i]);
      if (qz(v)) { found = r; break outer; }
    }
    if (!found) break;
    let m = 0;
    for (;;) { // division synthétique répétée
      const n = p.length - 1; const qn = Array(n); qn[n - 1] = p[n];
      for (let i = n - 1; i >= 1; i--) qn[i - 1] = qa(p[i], qm(qn[i], found));
      const rem = qa(p[0], qm(qn[0], found));
      if (!qz(rem)) break; p = qn; m++; if (p.length <= 1) break;
    }
    roots.push({ r: found, m });
  }
  return { roots, rest: p };
}
const sup = (k) => (k === 1 ? "" : "^{" + k + "}");
function polyTex(co, v = "X") {
  const terms = [];
  for (let i = co.length - 1; i >= 0; i--) {
    const c = co[i]; if (qz(c)) continue;
    const neg = c.n < 0n; const a = neg ? qneg(c) : c; const one = qeq(a, Q1);
    const body = i === 0 ? qtex(a) : (one ? "" : (a.d === 1n ? qtex(a) : "\\left(" + qtex(a) + "\\right)")) + v + sup(i);
    terms.push({ neg, body });
  }
  if (!terms.length) return "0";
  return terms.map((t, k) => (k === 0 ? (t.neg ? "-" : "") : t.neg ? " - " : " + ") + t.body).join("");
}
const lamPow = (l) => (l.d === 1n && l.n >= 0n ? String(l.n) : "\\left(" + qtex(l) + "\\right)") + "^n";
function sumTex(terms) { // [{c:Q, lam:Q|null}] → expression LaTeX
  const parts = terms.filter((t) => !qz(t.c)).map((t) => {
    const neg = t.c.n < 0n; const a = neg ? qneg(t.c) : t.c;
    let body;
    if (!t.lam) body = qtex(a);
    else if (qeq(a, Q1)) body = lamPow(t.lam);
    else body = (a.d === 1n ? qtex(a) : "\\frac{" + a.n + "}{" + a.d + "}") + " \\cdot " + lamPow(t.lam);
    return { neg, body };
  });
  if (!parts.length) return "0";
  return parts.map((t, k) => (k === 0 ? (t.neg ? "-" : "") : t.neg ? " - " : " + ") + t.body).join("");
}
const toQ = (s) => { s = String(s).replace(",", "."); const [i, f = ""] = s.split("."); return Q(BigInt(i + f), 10n ** BigInt(f.length)); };
const clean = (t) => String(t).normalize("NFKC").replace(/[−–—]/g, "-").replace(/\u00a0/g, " ");
/* Définition « f(x,y,z)=(…;…;…) » → matrice A, ou null */
function parseEndo(text) {
  const t = clean(text);
  const m = /\bf\s*\(\s*([a-z](?:\s*,\s*[a-z]){1,3})\s*\)\s*=\s*\(([^)]*)\)/i.exec(t);
  if (!m) return null;
  const vars = m[1].split(",").map((v) => v.trim().toLowerCase()); const n = vars.length;
  const comps = m[2].split(/[;,]/).map((c) => c.trim()).filter(Boolean);
  if (comps.length !== n) return null;
  const A = [];
  for (const c of comps) {
    const row = Array(n).fill(Q0); let rest = c.replace(/\s+/g, "");
    const re = /([+-]?)(\d+(?:[.,]\d+)?)?\*?([a-z])/gi; let mm, used = "";
    while ((mm = re.exec(rest))) {
      if (used && mm[1] === "") return null; // « x*y », « xy » : pas une forme linéaire
      const j = vars.indexOf(mm[3].toLowerCase()); if (j < 0) return null;
      let co = mm[2] ? toQ(mm[2]) : Q1; if (mm[1] === "-") co = qneg(co);
      row[j] = qa(row[j], co); used += mm[0];
    }
    if (used !== rest) return null; // terme non linéaire ou inconnu : on n'y touche pas
    A.push(row);
  }
  return { A, vars, n, text: t };
}
function parseVectors(t, n) {
  const out = [];
  for (const m of t.matchAll(/\b([A-Z])\s*(\d)\s*=\s*([^;\n]+)/g)) {
    const v = Array(n).fill(Q0); let any = false, used = "";
    const rest = m[3].replace(/\s+/g, "");
    for (const mm of rest.matchAll(/([+-]?)(\d+(?:[.,]\d+)?)?\*?e(\d)/g)) {
      const j = +mm[3] - 1; if (j < 0 || j >= n) return null;
      let co = mm[2] ? toQ(mm[2]) : Q1; if (mm[1] === "-") co = qneg(co); v[j] = qa(v[j], co); any = true; used += mm[0];
    }
    if (any && used.length >= rest.replace(/[,.]$/, "").length - 1) out.push({ name: m[1] + m[2], v });
  }
  return out.length === n ? out : null;
}
function linAlgSolve(text) {
  const e = parseEndo(text); if (!e) return null;
  const { A, n, vars } = e; const names = vars;
  const I = mI(n);
  const sub = (l) => A.map((r, i) => r.map((v, j) => (i === j ? qs(v, l) : v)));
  const L = []; const push = (s) => L.push(s);
  const base = (k) => "e_" + (k + 1);
  push("**Résolution exacte** (calculée par l'outil en arithmétique rationnelle, sans arrondi ; le modèle n'intervient pas).\n");
  // 1) matrice
  push("### 1) Matrice de $f$ dans la base canonique\n");
  push("Les colonnes de $A$ sont les images $f(e_j)$ :\n");
  push("$$A=" + mTex(A) + "\\qquad {}^tA=" + mTex(mT(A)) + "$$\n");
  // 2) noyau, image, rang
  const ker = nullspace(A).map(intVec); const { piv } = rref(A); const rk = piv.length;
  const imgBasis = piv.map((c) => A.map((r) => r[c]));
  push("### 2) Noyau, image, rang\n");
  push("**a) Noyau** : on résout $AX=0$ par échelonnage (Gauss).\n");
  if (!ker.length) push("$N=\\{0\\}$ : $f$ est injective, il n'y a pas de base à donner.\n");
  else push("$N=\\ker f=\\mathrm{Vect}\\left(" + ker.map(vTex).join(",\\ ") + "\\right)$, donc $\\dim N=" + ker.length + "$ et " + (ker.length === 1 ? "ce vecteur forme une base." : "ces vecteurs forment une base.") + "\n");
  push("**b) Image** : $I=\\mathrm{Vect}(" + [...Array(n).keys()].map((k) => "f(" + base(k) + ")").join(",") + ")$. Les colonnes " + piv.map((c) => c + 1).join(", ") + " de $A$ sont indépendantes et engendrent les autres :\n");
  push("$$I=\\mathrm{Vect}\\left(" + imgBasis.map(vTex).join(",\\ ") + "\\right)$$\n");
  const left = nullspace(mT(A)).map(intVec);
  if (left.length) push("Équation" + (left.length > 1 ? "s" : "") + " de $I$ : " + left.map((w) => "$" + w.map((c, i) => [c, names[i]]).filter(([c]) => !qz(c)).map(([c, v], k) => (k === 0 ? (c.n < 0n ? "-" : "") : c.n < 0n ? " - " : " + ") + (qeq(c.n < 0n ? qneg(c) : c, Q1) ? "" : qtex(c.n < 0n ? qneg(c) : c)) + v).join("") + "=0$").join(" et ") + ".\n");
  push("**c) Rang** : $\\mathrm{rg}(f)=" + rk + "$. Vérification (rang–nullité) : $" + rk + "+" + ker.length + "=" + n + "$.\n");
  // 3) polynôme caractéristique
  const cp = charPoly(A); const sgn = n % 2 === 0 ? Q1 : Q(-1); const PA = cp.map((c) => qm(c, sgn));
  const { roots, rest } = ratRoots(PA);
  const total = roots.reduce((s, r) => s + r.m, 0);
  push("### 3) Polynôme caractéristique\n");
  const vm = "\\begin{vmatrix}" + A.map((r, i) => r.map((v, j) => (i === j ? (qz(v) ? "-X" : qtex(v) + "-X") : qtex(v))).join(" & ")).join(" \\\\ ") + "\\end{vmatrix}";
  push("$$P_A(X)=" + vm + "=" + polyTex(PA) + "$$\n");
  const fac = roots.map((r) => (qz(r.r) ? "X" : "(X" + (r.r.n < 0n ? "+" : "-") + qtex(r.r.n < 0n ? qneg(r.r) : r.r) + ")") + sup(r.m)).join("");
  const lead = qeq(PA[n], Q1) ? "" : qeq(PA[n], Q(-1)) ? "-" : qtex(PA[n]);
  const split = total === n;
  if (roots.length) push("Factorisation : $P_A(X)=" + lead + fac + (split ? "" : "\\,(\\dots)") + "$" + (split ? "." : ", mais un facteur de degré " + (rest.length - 1) + " n'a pas de racine rationnelle.") + "\n");
  // diagonalisabilité
  push("**b) Diagonalisation**\n");
  let eig = [];
  if (split) {
    eig = roots.map((r) => ({ lam: r.r, mult: r.m, vecs: nullspace(sub(r.r)).map(intVec) }));
    push("Valeurs propres : " + eig.map((x) => "$" + qtex(x.lam) + "$ (multiplicité " + x.mult + ", sous-espace propre de dimension " + x.vecs.length + ")").join(" ; ") + ".\n");
    for (const x of eig) push("- $E_{" + qtex(x.lam) + "}=\\mathrm{Vect}\\left(" + x.vecs.map(vTex).join(",\\ ") + "\\right)$\n");
    const ok = eig.every((x) => x.vecs.length === x.mult);
    if (eig.length === n) push("\n$A$ possède **" + n + " valeurs propres distinctes** : elle est **diagonalisable**.\n");
    else push("\n" + (ok ? "Pour chaque valeur propre, la dimension du sous-espace propre égale la multiplicité : $A$ est **diagonalisable**." : "Il existe une valeur propre dont le sous-espace propre est de dimension strictement inférieure à la multiplicité : $A$ n'est **pas diagonalisable**.") + "\n");
    eig.ok = ok;
  } else push("Le polynôme n'est pas scindé sur $\\mathbb{Q}$ : la suite de l'étude (valeurs propres irrationnelles ou complexes) n'est pas traitée par cet outil.\n");
  // 4-6) base B1, P, D, Aⁿ
  const us = parseVectors(text.normalize("NFKC").replace(/[−–—]/g, "-"), n);
  let P = null, Pn = null;
  if (us) {
    P = mT(us.map((u) => u.v)); const dP = det(P);
    push("### 4) Famille " + us.map((u) => "$" + u.name[0] + "_" + u.name.slice(1) + "$").join(", ") + "\n");
    push("**a)** Les coordonnées dans la base canonique forment les colonnes de la matrice de passage $P$ de $B$ à $B_1$ **(b)** :\n");
    push("$$P=" + mTex(P) + "$$\n");
    push("$\\det P=" + qtex(dP) + (qz(dP) ? "=0$ : la famille est **liée**, ce n'est pas une base." : "\\neq 0$ : la famille est **libre** et contient $" + n + "$ vecteurs dans $\\mathbb{R}^" + n + "$, donc c'est une **base**, et $P$ est **inversible**.") + "\n");
    if (!qz(dP)) {
      Pn = mInv(P); push("**c)** $P$ est inversible et :\n\n$$P^{-1}=" + mTex(Pn) + "$$\n");
      const D = mMul(mMul(Pn, A), P); const isDiag = D.every((r, i) => r.every((v, j) => i === j || qz(v)));
      push("### 5) $D=P^{-1}AP$\n");
      if (isDiag) {
        push("**a)** $$D=P^{-1}AP=" + mTex(D) + "$$\n");
        push("Donc " + D.map((r, i) => "$" + ["a", "b", "c", "d"][i] + "=" + qtex(r[i]) + "$").join(", ") + ".\n");
        push("**b)** Dans la base $B_1$ : " + us.map((u, i) => "$f(" + u.name[0] + "_" + u.name.slice(1) + ")=" + (qz(D[i][i]) ? "0" : qeq(D[i][i], Q1) ? u.name[0] + "_" + u.name.slice(1) : qtex(D[i][i]) + u.name[0] + "_" + u.name.slice(1)) + "$").join(" ; ") + ".\n");
        // Aⁿ
        const lam = D.map((r, i) => r[i]); const uniq = [];
        lam.forEach((l) => { if (!uniq.some((u) => qeq(u, l))) uniq.push(l); });
        const An = A.map((_, i) => A.map((__, j) => {
          const terms = uniq.filter((l) => !qz(l)).map((l) => {
            let c = Q0; lam.forEach((lk, k) => { if (qeq(lk, l)) c = qa(c, qm(P[i][k], Pn[k][j])); });
            return { c, lam: qeq(l, Q1) ? null : l };
          });
          return sumTex(terms);
        }));
        push("### 6) Calcul de $A^n$\n");
        push("$D^n=\\mathrm{diag}(" + lam.map((l) => (qz(l) ? "0" : qeq(l, Q1) ? "1" : lamPow(l))).join(",") + ")$ et $A^n=PD^nP^{-1}$, d'où, pour $n\\ge 1$ :\n");
        push("$$A^n=\\begin{pmatrix}" + An.map((r) => r.join(" & ")).join(" \\\\ ") + "\\end{pmatrix}$$\n");
        // contrôle : n=1 et n=2
        const ev = (k) => A.map((_, i) => A.map((__, j) => { let s = Q0; lam.forEach((l, q) => { let pw = Q1; for (let t = 0; t < k; t++) pw = qm(pw, l); s = qa(s, qm(qm(P[i][q], pw), Pn[q][j])); }); return s; }));
        if (!mEq(ev(1), A) || !mEq(ev(2), mMul(A, A))) return null;
      } else push("$P^{-1}AP$ n'est pas diagonale ; les vecteurs de la famille ne sont pas tous des vecteurs propres.\n");
    }
  } else if (split && eig.ok && eig.length) {
    const vs = eig.flatMap((x) => x.vecs.map((v) => ({ lam: x.lam, v })));
    P = mT(vs.map((x) => x.v)); Pn = mInv(P);
    if (Pn) {
      push("### Matrice de passage et forme diagonale\n");
      push("En prenant une base de vecteurs propres : $$P=" + mTex(P) + ",\\qquad D=" + mTex(mMul(mMul(Pn, A), P)) + "$$\n");
    }
  }
  // contrôles internes : chaque vecteur propre et chaque vecteur du noyau doivent vérifier la relation
  for (const k of ker) if (!mEq(mMul(A, mT([k])), mT([k]).map((r) => r.map(() => Q0)))) return null;
  for (const x of eig) for (const v of x.vecs) if (!mEq(mMul(A, mT([v])), mT([v]).map((r) => r.map((c) => qm(c, x.lam))))) return null;
  if (us) push("\n*Les parties qui demandent une démonstration rédigée (justifications) sont à rédiger avec les résultats ci-dessus ; la partie 7 (suites récurrentes) n'est pas traitée automatiquement.*");
  return L.join("\n");
}

return linAlgSolve;
})();

/* Noms propres de la réponse absents des sources : signe d'une invention (ex. « Éric Adams » absent des extraits) */
function unsupportedNames(answer, ctxText) {
  const base = norm(ctxText);
  const out = new Set();
  const NAME = /([A-ZÀ-Ý][a-zà-ÿ'’]+(?:-[A-ZÀ-Ý][a-zà-ÿ'’]+)*(?:\s+[A-ZÀ-Ý][a-zà-ÿ'’]+(?:-[A-ZÀ-Ý][a-zà-ÿ'’]+)*)?)/g;
  // on ignore le 1er mot de chaque phrase (majuscule de début de phrase : « Mais », « Selon »…)
  for (const seg of String(answer).split(/(?<=[.!?:»"])\s+|\n+/)) {
    const rest = seg.replace(/^\s*[^\s]+\s*/, " ");
    for (const m of rest.matchAll(NAME)) {
      const full = m[1];
      if (full.split(/[\s-]+/).some((w) => w.length > 2 && !base.includes(norm(w)))) out.add(full);
    }
  }
  return [...out].filter((w) => !STOP.has(norm(w))).slice(0, 3);
}
/* Exercice / problème à résoudre : pas de recherche web (Wikipédia ne résout rien), le modèle raisonne seul */
const isProblem = (t) => /\b(calcule|calculer|résous|resous|démontre|demontre|détermine|determine|exprime|trouve la valeur|montre que)\b/i.test(t) && /\d/.test(t);
const hasProper = (t) => [...String(t).matchAll(/(?:^|[\s'’])([A-ZÀ-Ý][\wÀ-ÿ-]{2,})/g)].some((m, i) => !STOP.has(norm(m[1])) && !(i === 0 && /^\s*[A-ZÀ-Ý]/.test(String(t)) && String(t).trim().indexOf(m[1]) === 0));
function wantsFacts(t) {
  const s = String(t).trim();
  if (FORCE.test(s)) return true;
  if (s.length < 8 || /```/.test(s)) return false;
  return WH.test(s) || /\?\s*$/.test(s);
}
const cleanQuery = (t) => String(t).trim().replace(FORCE, " ").replace(WH, "").replace(/^(?:un|une|le|la|les|l'|du|de la|des|d')\s*/i, "").replace(/[?!.]+$/g, "").slice(0, 120);

async function wikiSearch(q) {
  const c = sleepAbort(WEB_TIMEOUT);
  const u = `https://${WIKI_LANG}.wikipedia.org/w/api.php?action=query&format=json&origin=*&generator=search&gsrsearch=${encodeURIComponent(q)}&gsrlimit=3&prop=extracts%7Cinfo&exintro=1&explaintext=1&exchars=700&exlimit=3&inprop=url`;
  const r = await fetch(u, { signal: c.signal });
  if (!r.ok) throw new Error("wiki " + r.status);
  const j = await r.json();
  const pages = Object.values((j.query && j.query.pages) || {}).sort((a, b) => a.index - b.index);
  return pages.filter((p) => p.extract && p.extract.length > 40)
    .map((p) => ({ title: p.title, text: p.extract.trim(), url: p.fullurl || `https://${WIKI_LANG}.wikipedia.org/?curid=${p.pageid}` }));
}

let kbCache = null;
async function kbSearch(q) {
  if (kbCache === null) {
    try { const r = await fetch(KB_URL); const j = r.ok ? await r.json() : []; kbCache = Array.isArray(j) ? j : []; }
    catch (e) { kbCache = []; }
  }
  const words = [...new Set(norm(q).split(/[^a-z0-9]+/).filter((w) => w.length > 2))];
  if (!words.length) return [];
  const scored = [];
  for (const d of kbCache) {
    const title = norm(d.title || "");
    const chunks = String(d.text || "").split(/\n{2,}|(?<=\.)\s{2,}/).filter(Boolean);
    let best = "", bs = 0;
    for (const ch of chunks.length ? chunks : [String(d.text || "")]) {
      const n = norm(ch); let sc = 0;
      for (const w of words) if (n.includes(w)) sc++;
      if (sc > bs) { bs = sc; best = ch; }
    }
    const ts = words.filter((w) => title.includes(w)).length * 2;
    if (bs + ts > 0) scored.push({ sc: bs + ts, title: d.title, text: ((chunks[0] || "").trim() + (best !== chunks[0] ? " … " + best.trim() : "")).slice(0, 700), url: d.url });
  }
  return scored.sort((a, b) => b.sc - a.sc).slice(0, 3);
}

/* Recherche web réelle via la route Node /__web/search (DuckDuckGo sans clé, MDN pour le code, Brave si BRAVE_API_KEY est définie) */
let braveOK = null; // null = pas encore essayé, false = route absente / clé manquante (on se rabat sur Wikipédia)
async function braveSearch(q) {
  const c = sleepAbort(7000);
  const r = await fetch("/__web/search?q=" + encodeURIComponent(q), { signal: c.signal });
  if (r.status === 404 || r.status === 501) { const e = new Error("route de recherche web non configurée"); e.disabled = true; throw e; }
  if (!r.ok) throw new Error("recherche web HTTP " + r.status);
  const j = await r.json();
  return (j.results || []).filter((x) => x.description && x.description.length > 30).slice(0, 5)
    .map((x) => ({ title: x.title, text: x.description, url: x.url }));
}

const ctxCache = new Map();
/* Retourne { context, sources } ou null. Priorité : calcul → Wikipédia (si internet) → documents locaux. */
async function buildContext(text, mode, qOverride) {
  if (mode === "off") return null;
  const m = qOverride ? null : mathTry(text);
  if (m) return { direct: `**${m.expr.replace(/\*/g, " × ")} = ${m.result}**`, context: "", sources: [{ title: "Calcul exact (mathjs) — sans passer par le modèle" }] };
  if (isProblem(text)) return null;
  if (!qOverride && !wantsFacts(text)) return null;
  const q = qOverride || cleanQuery(text);
  if (!q) return null;
  if (ctxCache.has(q)) return ctxCache.get(q);
  const kw = keywords(q);
  // Pertinence : un résultat doit contenir au moins un mot-clé de la question (évite « Côte d'Ivoire » pour « maire d'Abobo »)
  const properNouns = [...String(qOverride ? text + ' ' + q : q).matchAll(/(?:^|[\s'’])([A-ZÀ-Ý][\wÀ-ÿ-]{2,})/g)].map((m) => norm(m[1])).filter((w) => !STOP.has(w));
  // si la question contient un nom propre (« Abobo »), le résultat doit le contenir ; sinon n'importe quel mot-clé
  const need = properNouns.length ? properNouns : kw;
  const relevant = (hs) => hs.filter((h) => { const n = norm(h.title + " " + h.text); return !need.length || need.some((w) => n.includes(w)); });
  let hits = [];
  const tryWiki = async (x) => {
    try { const r = relevant(await wikiSearch(x)); console.info("[Umbrella] Wikipédia « " + x + " » →", r.length, "résultat(s) pertinent(s)"); return r; }
    catch (e) { console.info("[Umbrella] Wikipédia indisponible (« " + x + " ») :", e && e.message); return []; }
  };
  const online = typeof navigator === "undefined" || navigator.onLine !== false;
  if (online && braveOK !== false) {
    try { hits = await braveSearch(q); braveOK = true; console.info("[Umbrella] Recherche web « " + q + " » →", hits.length, "résultat(s)"); }
    catch (e) { if (e && e.disabled) braveOK = false; console.info("[Umbrella] Recherche web indisponible :", e && e.message, "→ repli sur Wikipédia"); hits = []; }
  }
  if (!hits.length && online) {
    hits = await tryWiki(q);
    if (!hits.length && kw.length) {
      // essais suivants sur le nom propre (« Abobo »), puis sur les mots-clés, plutôt que sur les mots génériques (« maire »)
      const proper = [...String(q).matchAll(/(?:^|[\s'’])([A-ZÀ-Ý][\wÀ-ÿ-]{2,})/g)].map((m) => m[1]).filter((w) => !STOP.has(norm(w)));
      const tries = [...new Set([...proper, ...kw.slice().sort((x, y) => y.length - x.length)])].slice(0, 3);
      for (const w of tries) { hits = await tryWiki(w); if (hits.length) break; }
    }
  }
  if (!hits.length) hits = await kbSearch(q);
  let out = null;
  if (hits.length) {
    let ctx = "", used = [];
    for (const h of hits) {
      const part = `[${used.length + 1}] ${h.title} : ${h.text}\n`;
      if ((ctx + part).length > CTX_CHARS) break;
      ctx += part; used.push({ title: h.title, url: h.url });
    }
    if (FRESH.test(text)) ctx += "(Ces informations peuvent dater.)\n";
    if (used.length) out = { context: ctx, sources: used };
  }
  ctxCache.set(q, out);
  return out;
}

/* ── Le modèle décide lui-même s'il doit chercher (passe courte, sans réflexion) ── */
const DECIDE_SYSTEM = "Tu décides s'il faut chercher sur internet avant de répondre. Réponds par UNE seule ligne : « CHERCHER: » suivi d'une requête de 2 à 6 mots si la question porte sur un fait précis, récent, une personne, un lieu ou une formule que tu pourrais ignorer ; sinon « NON ».";
const decidePrompt = (q) => "Exemples :\nQuestion : qui est le maire de Paris ?\nCHERCHER: maire de Paris\nQuestion : bonjour, ça va ?\nNON\nQuestion : explique la récursivité\nNON\nQuestion : donne la formule de l'énergie cinétique\nCHERCHER: énergie cinétique formule\nQuestion : album de Rihanna sorti en 2016\nCHERCHER: Rihanna album 2016\n\nQuestion : " + q + "\n";
function parseDecision(raw) {
  const m = /CHERCHER\s*:\s*([^\n]+)/i.exec(String(raw));
  if (!m) return null;
  const q = m[1].replace(/[«»"“”]/g, "").trim().slice(0, 80);
  return q.length >= 3 ? q : null;
}

/* ── Mode agent : le modèle décide seul d'utiliser un outil (chercher / calculer), l'app l'exécute puis il continue ── */
const BRIDGE_URL = "ws://127.0.0.1:5174"; // pont Telegram (telegram.js) ; "" pour désactiver
const USE_CONTEXT_SERVER = true; // true : le serveur Node (/__web/context) classe, cherche, lit les pages et prépare le contexte ; false : ancien fonctionnement à règles
const CONTEXT_TIMEOUT = 20000;   // ms (recherche + lecture de 3-4 pages)

/* ── Exercices : le modèle écrit l'expression (unités SI), l'app la calcule exactement ── */
const CALC_SYSTEM = "Tu convertis un exercice en UNE expression numérique en unités SI (mètres, secondes, kilogrammes). Réponds par UNE seule ligne : « CALCUL: » suivie de l'expression, avec + - * / ^ ( ) pi et la notation 1.49e11. Aucune unité, aucun texte.";
const calcPrompt = (q) => "Exemples :\nExercice : vitesse en m/s d'une voiture qui roule à 90 km/h\nCALCUL: 90*1000/3600\nExercice : force de gravitation entre 5.97e24 kg et 7.35e22 kg séparées de 384400 km\nCALCUL: 6.674e-11*5.97e24*7.35e22/(384400*1000)^2\nExercice : énergie cinétique d'une masse de 2 kg à 3 m/s\nCALCUL: 0.5*2*3^2\n\nExercice : " + q + "\n";
/* Garde-fou : le modèle recopie parfois l'exemple du prompt. Chaque nombre de l'expression doit venir de l'énoncé
   (ou être une constante usuelle : G, conversions d'unités…), en comparant les chiffres significatifs. */
const sig = (x) => String(x).toLowerCase().replace(/e[+-]?\d+$/, "").replace(/[.,]/g, "").replace(/^0+/, "").replace(/0+$/, "");
const KNOWN_SIG = new Set(["1", "2", "3", "4", "5", "6", "7", "8", "9", "24", "36", "864", "6674", "981", "2998", "314159"]);
function numbersOf(t) { return (String(t).match(/\d+(?:[.,]\d+)?/g) || []); }
function exprMatchesQuestion(expr, question) {
  const allowed = new Set(numbersOf(question).map(sig));
  const lits = String(expr).match(/\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi) || [];
  return lits.length > 0 && lits.every((l) => { const g = sig(l); return !g || KNOWN_SIG.has(g) || allowed.has(g); });
}
const calcPrompt2 = (q) => "Nombres de l'énoncé : " + (numbersOf(q).join(" ; ") || "aucun") + "\nExercice : " + q + "\nÉcris l'expression avec CES nombres (convertis les unités en SI). Une seule ligne.\nCALCUL:";
function evalSafe(raw) {
  const e = String(raw).replace(/[×·]/g, "*").replace(/\s+/g, "").replace(/(\d),(\d)/g, "$1.$2").replace(/[`$]/g, "");
  if (!e || e.length > 160 || !/^(?:[\d.eE+\-*/^()]|pi|sqrt|ln|log|sin|cos|tan|exp|abs)+$/i.test(e)) return null;
  try {
    let r;
    if (window.math) r = window.math.evaluate(e);
    else r = Function('"use strict";return (' + e.replace(/\^/g, "**").replace(/\bpi\b/gi, "Math.PI").replace(/\b(sqrt|sin|cos|tan|exp|abs)\b/g, "Math.$1").replace(/\bln\b/g, "Math.log").replace(/\blog\b/g, "Math.log10") + ")")();
    const n = typeof r === "number" ? r : r && typeof r.valueOf() === "number" ? r.valueOf() : NaN;
    return Number.isFinite(n) ? { expr: e, num: n } : null;
  } catch (err) { return null; }
}
function fmtNum(n) {
  if (n !== 0 && (Math.abs(n) >= 1e6 || Math.abs(n) < 1e-3)) {
    const [m, ex] = n.toExponential(4).split("e");
    return m.replace(".", ",").replace(/,?0+$/, "") + " × 10^" + parseInt(ex, 10);
  }
  return n.toLocaleString("fr-FR", { maximumSignificantDigits: 8 });
}

/* ── Réponses de démonstration hors-ligne ── */
const R = {
  md: `## ✨ Rendu riche\n\nJe peux afficher **du gras**, *de l'italique*, du \`code en ligne\`, des [liens](https://example.com), des listes et des tableaux :\n\n| Capacité | Démonstration |\n|---|---|\n| Titres | ✔ |\n| Tableaux | ✔ |\n| Code coloré | ✔ |\n\n> Un bloc de citation, sur fond doré discret.\n\n1. Premier élément\n2. Deuxième élément`,
  code: `Voici un exemple en **JavaScript** :\n\n\`\`\`javascript\n// Générateur de séquence dorée (ratio ≈ φ)\nfunction* fibonacci() {\n  let [a, b] = [0, 1];\n  while (true) { yield a; [a, b] = [b, a + b]; }\n}\nconst f = fibonacci();\nconsole.log([...Array(10)].map(() => f.next().value));\n\`\`\`\n\nEt en **Python** :\n\n\`\`\`python\ndef div_euclide(a: int, b: int) -> tuple[int, int]:\n    q, r = a // b, a % b\n    return q, r\n\nprint(div_euclide(17, 5))  # (3, 2)\n\`\`\``,
  math: `## ∑ Mathématiques\n\n**Identité d'Euler** :\n\n$$ e^{i\\pi} + 1 = 0 $$\n\n**Formule quadratique** :\n\n$$ x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a} $$\n\nEn ligne : $\\sum_{k=1}^{n} k = \\frac{n(n+1)}{2}$, et $\\int_{-\\infty}^{\\infty} e^{-x^2}\\,dx = \\sqrt{\\pi}$.`,
  think: `## 🧠 Réflexion structurée\n\nActivez le bouton 🧠 : chaque réponse est précédée d'un bloc « Raisonnement » dépliable.`,
  aide: `## ✦ Fonctionnalités\n\n**Messages** — Markdown complet, code avec coloration + copie, maths $\\LaTeX$, lecture vocale, copier/régénérer/vote.\n\n**Fichiers** — Joignez des pièces (📎) ; leur nom s'affiche sous votre message.\n\n**Voix** — 🎙 dictez ; 🔊 écoutez une réponse.\n\n**Conversations** — recherche, épingles, renommage, export Markdown/JSON/PDF, import JSON.\n\n**Moteurs** — serveur Flask local ou modèle WebGPU dans le navigateur (Réglages).`,
};
function demoReply(q) {
  const s = q.toLowerCase();
  if (/markdown|rendu/.test(s)) return R.md;
  if (/code|javascript|python|programme/.test(s)) return R.code;
  if (/math|formule|equation/.test(s)) return R.math;
  if (/réflexion|reflexion|raisonne|think/.test(s)) return R.think;
  if (/aide|fonctionnalité|help|sais.tu/.test(s)) return R.aide;
  if (/bonjour|salut|hello/.test(s)) return "Bonjour ! 👋 Comment puis-je vous aider aujourd'hui ?";
  if (/merci/.test(s)) return "Avec plaisir ! 🙏";
  if (/qui es|nom| comment|appel/.test(s)) return "Je suis **Umbrella✦**, une intelligence artificielle développée par **Sanogo**. Comment puis-je vous être utile aujourd'hui ?";
  return "Bonne question : _«" + (q.length > 110 ? q.slice(0, 110) + "…" : q) + "»_.";
}

function groupOf(c) {
  if (c.pinned) return "Épinglées";
  const d = Math.floor((new Date().setHours(0, 0, 0, 0) - new Date(c.created).setHours(0, 0, 0, 0)) / 864e5);
  return d <= 0 ? "Aujourd'hui" : d === 1 ? "Hier" : d <= 7 ? "7 derniers jours" : "Plus ancien";
}

function download(name, content, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 500);
}

function fileToDataUrl(f, max = 1024, q = 0.82) {
  return new Promise((res, rej) => {
    const fr = new FileReader();
    fr.onerror = rej;
    fr.onload = () => {
      const im = new Image();
      im.onerror = () => res(fr.result);
      im.onload = () => {
        const k = Math.min(1, max / Math.max(im.width, im.height));
        if (k === 1 && f.size < 300000) return res(fr.result);
        const cv = document.createElement("canvas");
        cv.width = Math.round(im.width * k);
        cv.height = Math.round(im.height * k);
        const g = cv.getContext("2d");
        g.fillStyle = "#fff";
        g.fillRect(0, 0, cv.width, cv.height);
        g.drawImage(im, 0, 0, cv.width, cv.height);
        res(cv.toDataURL("image/jpeg", q));
      };
      im.src = fr.result;
    };
    fr.readAsDataURL(f);
  });
}

function speak(t, toast) {
  try {
    const u = new SpeechSynthesisUtterance(t.replace(/[#*`_\\|>]/g, "").slice(0, 600));
    u.lang = "fr-FR";
    u.rate = 1.03;
    speechSynthesis.cancel();
    speechSynthesis.speak(u);
  } catch (e) { toast && toast("Synthèse vocale non disponible"); }
}

/* ════════════════════════════════════════════════════════════
   ICÔNES (ex src/components/icons)
   ════════════════════════════════════════════════════════════ */
const Svg = ({ children, size = 18, ...p }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...p}>{children}</svg>
);
const ArrowRightIcon = (p) => <Svg {...p}><path d="M5 12h14M13 6l6 6-6 6" /></Svg>;
const StopIcon = (p) => <Svg {...p}><rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" /></Svg>;
const BrainIcon = (p) => <Svg {...p}><path d="M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 6 1V4a3 3 0 0 0-3 0zM15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-6 1" /></Svg>;
const BotIcon = (p) => <Svg {...p}><rect x="4" y="8" width="16" height="12" rx="3" /><path d="M12 4v4M9 14h.01M15 14h.01" /></Svg>;
const UserIcon = (p) => <Svg {...p}><circle cx="12" cy="8" r="4" /><path d="M4 21a8 8 0 0 1 16 0" /></Svg>;

/* ── Progress (ex src/components/Progress.jsx) ── */
function Progress({ text, percentage = 0, total }) {
  return (
    <div className="prog">
      <div className="prog-bar" style={{ width: `${Math.min(100, percentage)}%` }}>
        {text} ({percentage.toFixed(1)}%{total == null || isNaN(total) ? "" : ` / ${formatBytes(total)}`})
      </div>
    </div>
  );
}

/* ════════════════════════════════════════════════════════════
   MESSAGES
   ════════════════════════════════════════════════════════════ */
function useTick(on) {
  const [, set] = useState(0);
  useEffect(() => {
    if (!on) return;
    const t = setInterval(() => set((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, [on]);
}

/* Exécution d'un bloc de code JavaScript : bac à sable Node côté serveur (/__run), sur clic uniquement */
async function runCodeBlock(btn) {
  const box = btn.closest(".runbox");
  const code = box && box.querySelector("code");
  const out = box && box.querySelector(".run-out");
  if (!code || !out) return;
  btn.disabled = true; btn.textContent = "⏳ …";
  out.hidden = false; out.textContent = "Exécution…";
  let r = null, err = "";
  try {
    const resp = await fetch("/__run", { method: "POST", headers: { "Content-Type": "application/json", "X-Umbrella-Run": "1" }, body: JSON.stringify({ code: code.textContent }), signal: AbortSignal.timeout(15000) });
    r = await resp.json().catch(() => null);
    if (!resp.ok) err = (r && r.error) || "HTTP " + resp.status;
  } catch (e) { err = "Serveur d'exécution injoignable (" + (e && e.message) + ")."; }
  btn.disabled = false; btn.textContent = "▶ Exécuter";
  out.textContent = "";
  const head = document.createElement("div");
  head.className = "run-head";
  const body = document.createElement("pre");
  body.className = "run-body";
  const fail = err || !r || !r.ok;
  if (err) { head.textContent = "✗ " + err; }
  else if (r.timedOut) { head.textContent = "✗ Interrompu : plus de 5 secondes"; }
  else if (r.truncated) { head.textContent = "✗ Trop de sortie (interrompu)"; }
  else { head.textContent = (r.ok ? "✓ Terminé" : "✗ Erreur (code " + r.exitCode + ")") + " — " + r.ms + " ms"; }
  body.textContent = r && !err ? ((r.stdout || "") + (r.stderr ? (r.stdout ? "\n" : "") + r.stderr : "")).trim() || "(aucune sortie)" : "";
  out.append(head);
  if (body.textContent) out.append(body);
  out.classList.toggle("bad", !!fail);
  if (r && !err && !r.ok && !r.timedOut) {
    const fix = document.createElement("button");
    fix.type = "button"; fix.className = "fixer"; fix.textContent = "🔧 Demander une correction au modèle";
    const msg = (r.stderr || r.stdout || "").trim().split("\n").filter((l) => l.trim()).slice(0, 8).join("\n").slice(0, 700);
    fix.onclick = () => window.dispatchEvent(new CustomEvent("Umbrella:fix", { detail: { text: "Ce code JavaScript produit une erreur :\n```\n" + msg + "\n```\nCorrige le code." } }));
    out.append(fix);
  }
}

function onBodyClick(e) {
  const rb = e.target.closest && e.target.closest(".runner");
  if (rb) { runCodeBlock(rb); return; }
  const b = e.target.closest && e.target.closest(".copier");
  if (!b) return;
  const code = b.parentElement.querySelector("code");
  navigator.clipboard.writeText(code ? code.textContent : "");
  b.textContent = "✓";
  setTimeout(() => (b.textContent = "Copier"), 1400);
}

function MemoryPanel() {
  const [tick, setTick] = useState(0);
  const [open, setOpen] = useState(false);
  const facts = memFacts("local");
  void tick;
  return (
    <div className="orow" style={{ flexDirection: "column", alignItems: "stretch", gap: 6 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <span>🧠 Mémoire durable : {facts.length} fait{facts.length > 1 ? "s" : ""}</span>
        <button className="btn" onClick={() => setOpen(!open)}>{open ? "Masquer" : "Voir"}</button>
      </div>
      {open && (
        <div style={{ fontSize: 12.5 }}>
          {facts.length === 0 && <div style={{ color: "var(--sub)" }}>Rien pour l'instant. Dites par exemple « retiens que j'étudie à Abidjan » ou « je m'appelle … ».</div>}
          {facts.map((f) => (
            <div key={f.id} style={{ display: "flex", gap: 8, alignItems: "flex-start", padding: "3px 0" }}>
              <span style={{ flex: 1 }}>{f.text}</span>
              <button className="tool" title="Oublier" aria-label="Oublier" onClick={() => { memRemove("local", [f.id]); setTick((x) => x + 1); }}>✕</button>
            </div>
          ))}
          {facts.length > 0 && <button className="btn" style={{ marginTop: 6 }} onClick={() => { if (window.confirm("Effacer toute la mémoire durable ?")) { memRemove("local", facts.map((f) => f.id)); setTick((x) => x + 1); } }}>Tout effacer</button>}
        </div>
      )}
    </div>
  );
}
function ThinkBrainIcon({ active = false }) {
  return (
    <svg
      className={"think-brain" + (active ? " is-thinking" : "")}
      xmlns="http://www.w3.org/2000/svg"
      width="22"
      height="22"
      viewBox="0 0 32 32"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M16 6v3.33M16 6c0-2.65 3.25-4.3 5.4-2.62 1.2.95 1.6 2.65.95 4.04a3.63 3.63 0 0 1 4.61.16 3.45 3.45 0 0 1 .46 4.37 5.32 5.32 0 0 1 1.87 4.75c-.22 1.66-1.39 3.6-3.07 4.14M16 6c0-2.65-3.25-4.3-5.4-2.62a3.37 3.37 0 0 0-.95 4.04 3.65 3.65 0 0 0-4.6.16 3.37 3.37 0 0 0-.49 4.27 5.57 5.57 0 0 0-1.85 4.85 5.3 5.3 0 0 0 3.07 4.15M16 9.33v17.34m0-17.34c0 2.18 1.82 4 4 4m6.22 7.5c.67 1.3.56 2.91-.27 4.11a4.05 4.05 0 0 1-4.62 1.5c0 1.53-1.05 2.9-2.66 2.9A2.7 2.7 0 0 1 16 26.66m10.22-5.83a4.05 4.05 0 0 0-3.55-2.17m-16.9 2.18a4.05 4.05 0 0 0 .28 4.1c1 1.44 2.92 2.09 4.59 1.5 0 1.52 1.12 2.88 2.7 2.88A2.7 2.7 0 0 0 16 26.67M5.78 20.85a4.04 4.04 0 0 1 3.55-2.18" />
    </svg>
  );
}
function ThinkBlock({ open, onToggle, label, text, active = false }) {
  return (
    <div className={"think" + (open ? " open" : "")}>
      <button
        type="button"
        className="tk"
        onClick={onToggle}
        aria-expanded={open}
      >
        <span className="arr">▶</span>

        <ThinkBrainIcon active={active} />

        <span>{label}</span>

        <span className="think-action">
          {open ? "Masquer" : "Afficher"}
        </span>
      </button>

      <div className="tc">
        {text}
      </div>
    </div>
  );
}
const UserMsg = React.memo(function UserMsg({ m, onEdit, onCopy, onZoom }) {
  return (
    <div className="m-user">
      <div className="bb">
        {m.imgs && m.imgs.length > 0 && (
          <div className="uimgs">{m.imgs.map((s, i) => <img key={i} src={s} alt="Image jointe" onClick={() => onZoom(s)} />)}</div>
        )}
        {m.atts && m.atts.length > 0 && (
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
            {m.atts.map((a, i) => <span className="attach" key={i}>📎 <span>{a}</span></span>)}
          </div>
        )}
        {m.c}
      </div>
      <div className="uact">
        <button className="tool" title="Copier" aria-label="Copier" onClick={() => onCopy(m.c)}>⧉</button>
        <button className="tool" title="Modifier et renvoyer" aria-label="Modifier et renvoyer" onClick={() => onEdit(m.id)}>✏</button>
      </div>
    </div>
  );
});

const BotMsg = React.memo(function BotMsg({ m, busy, onCopy, onRegen, onFb, onSpeak, onToggleThink }) {
  const html = useMemo(() => md(m.c), [m.c]);
  return (
    <div className="m-bot">
      <div className="col">
        <div className="who">Umbrella <span className="badge">Umbrella</span></div>
        {m.think && (
          <ThinkBlock open={!!m.thinkOpen} onToggle={() => onToggleThink(m.id)} text={m.think}
            label={"Raisonnement" + (m.thinkSecs ? " — " + m.thinkSecs + "s" : "")} />
        )}
        <div className="body" onClick={onBodyClick} dangerouslySetInnerHTML={{ __html: html }} />
        {m.src && m.src.length > 0 && (
          <div className="srcs">Sources : {m.src.map((x, i) => (
            <span key={i}>{i > 0 && " · "}{x.url ? <a href={x.url} target="_blank" rel="noopener noreferrer">{x.title}</a> : x.title}</span>
          ))}</div>
        )}
        {m.offline && <div className="offline-tag">🔌 Serveur injoignable — réponse hors-ligne</div>}
        <div className={"tools" + (busy ? "" : " on")}>
          <button className="tool" title="Copier" onClick={() => onCopy(m.c)}>⧉</button>
          <button className="tool" title="Régénérer" onClick={onRegen}>↻</button>
          <button className={"tool" + (m.fb === 1 ? " on" : "")} title="Bonne réponse" onClick={() => onFb(m.id, 1)}>👍</button>
          <button className={"tool" + (m.fb === -1 ? " off" : "")} title="Mauvaise réponse" onClick={() => onFb(m.id, -1)}>👎</button>
          {typeof window !== "undefined" && window.speechSynthesis && <button className="tool" title="Écouter" onClick={() => onSpeak(m.c)}>🔊</button>}
        </div>
      </div>
    </div>
  );
});

function LiveMsg({ live, onToggleThink, onRetry }) {
  useTick(live.phase === "think");
  const secs = live.thinkTs ? Math.floor((performance.now() - live.thinkTs) / 1000) : 0;
  const label = live.phase === "think" ? "Réflexion — " + secs + "s" : "Réflexion" + (live.thinkSecs ? " — " + live.thinkSecs + "s" : "");
  const html = useMemo(() => md(live.shown), [live.shown]);
  return (
    <div className="m-bot">
      <div className="col">
        <div className="who">Umbrella <span className="badge">Umbrella</span></div>
        {live.think && (
  <ThinkBlock
    open={!!live.thinkOpen}
    onToggle={onToggleThink}
    label={
      live.phase === "think"
        ? "Réflexion en cours"
        : "Raisonnement terminé"
    }
    text={live.think}
    active={live.phase === "think"}
  />
)}
        {live.err ? (
          <div className="body">
            <div>⚠ {live.err}</div>
            <button className="btn" style={{ marginTop: 10 }} onClick={onRetry}>↻ Réessayer</button>
          </div>
        ) : live.phase === "wait" || (live.phase === "think" && !live.shown) ? (
          live.phase === "wait" ? <div className="typer"><span /><span /><span /></div> : null
        ) : (
          <div className="body" onClick={onBodyClick}>
            <div dangerouslySetInnerHTML={{ __html: html }} /><span className="cur" />
          </div>
        )}
      </div>
    </div>
  );
}

/* ════════════════════════════════════════════════════════════
   APPLICATION
   ════════════════════════════════════════════════════════════ */
export default function Umbrella() {
  const [ready, setReady] = useState(false);
  useEffect(() => { loadVendor().then(() => setReady(true)); }, []);
  return ready ? <UmbrellaApp /> : null;
}

function UmbrellaApp() {
  const init = useRef(null);
  if (!init.current) init.current = loadState();

  const [convos, setConvos] = useState(init.current.convos);
  const [active, setActive] = useState(init.current.active);
  const [username, setUsername] = useState(init.current.username);
  const [set, setSet] = useState(init.current.set);
  const [nameDraft, setNameDraft] = useState("");

  const [input, setInput] = useState(() => init.current.convos[init.current.active]?.draft || "");
  const [atts, setAtts] = useState([]);
  const [thinking, setThinking] = useState(false);
  const [gen, setGen] = useState(false);
  const [live, setLive] = useState(null);
  const [q, setQ] = useState("");
  const [sideOpen, setSideOpen] = useState(false);
  const [modal, setModal] = useState(null); // "set" | "keys" | null
  const [lb, setLb] = useState(null);
  const [toastMsg, setToastMsg] = useState("");
  const [toastOn, setToastOn] = useState(false);
  const [serverOK, setServerOK] = useState(null);
  const [visionOK, setVisionOK] = useState(true);
  const [rec, setRec] = useState(false);
  const [jump, setJump] = useState(false);
  const [dropOn, setDropOn] = useState(false);

  // Moteur local (WebGPU)
  const [lstatus, setLstatus] = useState("off"); // off | checking | nogpu | idle | downloading | loading | ready
  const [lmsg, setLmsg] = useState("");
  const [lerror, setLerror] = useState("");
  const [dlFile, setDlFile] = useState("");
  const [dlPct, setDlPct] = useState(0);
  const [tps, setTps] = useState(0);

  const chatRef = useRef(null);
  const inRef = useRef(null);
  const toastT = useRef(null);
  const g = useRef({ stop: false, ctrl: null });
  const worker = useRef(null);
  const bridgeSocket = useRef(null);   // pont Telegram (WebSocket local vers telegram.js)
  const telegramJob = useRef(null);
  const lstatusRef = useRef(lstatus);
  lstatusRef.current = lstatus;
  const startGenRef = useRef(null);
  const stopGenRef = useRef(null);
  const localH = useRef(null);
  const recRef = useRef(null);
  const nameRef = useRef(null);

  const cur = convos[active];
  const engine = HAS_SERVER ? set.engine : "local";
  const engineRef = useRef(engine);
  engineRef.current = engine;
  startGenRef.current = (...a) => startGen(...a);
  stopGenRef.current = () => stopGen();
  const latest = useRef({});

  const toast = useCallback((m) => {
    setToastMsg(m);
    setToastOn(true);
    clearTimeout(toastT.current);
    toastT.current = setTimeout(() => setToastOn(false), 2200);
  }, []);

  /* ── Persistance ── */
  useEffect(() => {
    const t = setTimeout(() => {
      try { localStorage.setItem(KEY, JSON.stringify({ convos, active, username, set })); }
      catch (e) { toast("⚠ Stockage local plein — exportez puis supprimez d'anciennes conversations"); }
    }, 250);
    return () => clearTimeout(t);
  }, [convos, active, username, set, toast]);

  /* ── Réglages appliqués au document ── */
  useEffect(() => {
    const r = document.documentElement;
    r.dataset.theme = set.theme;
    r.dataset.anim = set.anim;
    r.style.setProperty("--fs", set.fs + "px");
    r.style.setProperty("--width", set.width);
    let meta = document.querySelector("meta[name=theme-color]");
    if (!meta) { meta = document.createElement("meta"); meta.name = "theme-color"; document.head.appendChild(meta); }
    meta.content = set.theme === "ivoire" ? "#faf6ec" : "#0b0704";
    document.title = "Umbrella";
  }, [set]);

  /* ── Brouillon par conversation ── */
  useEffect(() => {
    setConvos((cs) => (cs[active] && cs[active].draft !== input ? { ...cs, [active]: { ...cs[active], draft: input } } : cs));
  }, [input, active]);
  useEffect(() => {
    const el = inRef.current;
    if (el) { el.style.height = "auto"; el.style.height = Math.min(el.scrollHeight, 190) + "px"; }
  }, [input]);

  /* ── Serveur : capacités ── */
  useEffect(() => {
    if (engine !== "server") return;
    let ok = true;
    fetch(API_BASE + "/capabilities").then((r) => r.json()).then((d) => {
      if (!ok) return;
      setServerOK(true);
      setVisionOK(!!d.vision);
    }).catch(() => ok && setServerOK(false));
    return () => { ok = false; };
  }, [engine]);

  /* ── Scroll ── */
  const stick = useCallback((force) => {
    const el = chatRef.current;
    if (!el) return;
    const far = el.scrollHeight - el.scrollTop - el.clientHeight < 180;
    if (force || far) el.scrollTop = el.scrollHeight;
  }, []);
  useEffect(() => { stick(false); }, [live, stick]);
  useEffect(() => { stick(true); }, [active, cur && cur.msgs.length, stick]);

  /* ════════ MOTEUR LOCAL : Web Worker (ex App.jsx) ════════ */
  useEffect(() => {
    if (engine !== "local" || worker.current) return;
    if (!WEBGPU_OK) { setLstatus("nogpu"); return; }
    const abs = (u) => new URL(u, window.location.origin).href;
    const src = `const ORIGIN=${JSON.stringify(window.location.origin)};const ORT_URL=${JSON.stringify(abs(ORT_URL))};const TRANSFORMERS_URL=${JSON.stringify(abs(TRANSFORMERS_URL))};\n` + WORKER_SRC;
    const url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
    const w = new Worker(url, { type: "module" });
    worker.current = w;
    setLstatus("checking");
    w.onmessage = (e) => {
      const d = e.data;
      switch (d.status) {
        case "success": setLstatus((s) => (s === "checking" ? "idle" : s)); break;
        case "loading": setLstatus("loading"); setLmsg(d.data); break;
        case "ready": setLstatus("ready"); setLmsg(""); break;
        case "start": case "update": case "complete":
          localH.current && localH.current[d.status] && localH.current[d.status](d);
          break;
        case "error":
          if (localH.current && localH.current.error) localH.current.error(d.data);
          else { setLerror(d.data || "Erreur"); setLstatus((s) => (s === "checking" ? "nogpu" : s === "loading" ? "idle" : s)); }
          break;
        default:
      }
    };
    w.onerror = (e) => { setLerror(e.message || "Erreur du worker"); setLstatus("idle"); };
    w.postMessage({ type: "check" });
  }, [engine]);
  useEffect(() => () => { worker.current && worker.current.terminate(); worker.current = null; }, []);

  useEffect(() => {
    const h = (ev) => { setInput((ev.detail && ev.detail.text) || ""); if (inRef.current) inRef.current.focus(); };
    window.addEventListener("Umbrella:fix", h);
    return () => window.removeEventListener("Umbrella:fix", h);
  }, []);

  /* ════════ PONT TELEGRAM : WebSocket local vers telegram.js ════════ */
  useEffect(() => {
    if (!BRIDGE_URL) return;
    let socket = null, retryTimer = null, disposed = false;
    const reply = (obj) => { try { if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(obj)); } catch (e) { /* ignore */ } };
    function connect() {
      if (disposed) return;
      try {
        socket = new WebSocket(BRIDGE_URL);
        bridgeSocket.current = socket;
        socket.onopen = () => { console.info("[Umbrella] Pont Telegram connecté."); if (lstatusRef.current === "ready") reply({ type: "Umbrella:ready" }); };
        socket.onmessage = (event) => {
          let data; try { data = JSON.parse(event.data); } catch { return; }
          if (data.type === "Umbrella:bridge-ready") { if (lstatusRef.current === "ready") reply({ type: "Umbrella:ready" }); return; }
          if (data.type === "Umbrella:stop") { if (telegramJob.current && telegramJob.current.id === data.id) stopGenRef.current(); return; }
          if (data.type !== "Umbrella:generate" || !data.id) return;
          if (engineRef.current === "local" && lstatusRef.current !== "ready") { reply({ type: "Umbrella:error", id: data.id, message: "Le modèle local n'est pas chargé. Chargez le modèle dans Umbrella avant d'utiliser Telegram." }); return; }
          if (g.current.running || telegramJob.current) { reply({ type: "Umbrella:error", id: data.id, message: "Umbrella est déjà en cours de génération." }); return; }
          const convId = "telegram:" + String(data.chatId || "default");
          const history = (Array.isArray(data.history) ? data.history : []).map((item, i) => ({ id: "tg-h-" + Date.now() + "-" + i, role: item.role === "user" ? "user" : "bot", c: String(item.content || ""), h: "Telegram" }));
          history.push({ id: "tg-u-" + Date.now(), role: "user", c: String(data.text || ""), h: "Telegram" });
          telegramJob.current = { id: data.id, chatId: data.chatId };
          setConvos((cs) => ({ ...cs, [convId]: { ...(cs[convId] || { id: convId, title: "Telegram", created: Date.now(), draft: "" }), msgs: history } }));
          startGenRef.current(convId, String(data.text || ""), [], history);
        };
        socket.onclose = () => { if (bridgeSocket.current === socket) bridgeSocket.current = null; telegramJob.current = null; if (!disposed) retryTimer = setTimeout(connect, 2000); };
        socket.onerror = () => {};
      } catch (error) { if (!disposed) retryTimer = setTimeout(connect, 2000); }
    }
    connect();
    return () => { disposed = true; clearTimeout(retryTimer); if (socket) { socket.onclose = null; try { socket.close(); } catch (e) { /* ignore */ } } if (bridgeSocket.current === socket) bridgeSocket.current = null; };
  }, []);
  useEffect(() => {
    const sk = bridgeSocket.current;
    if (lstatus === "ready" && sk && sk.readyState === WebSocket.OPEN) sk.send(JSON.stringify({ type: "Umbrella:ready" }));
  }, [lstatus]);

  async function loadLocalModel() {
    try {
      setLerror(""); setLstatus("downloading"); setDlPct(0); setDlFile("Vérification des fichiers locaux...");
      const res = await fetch("/__model/download", { method: "POST" });
      if (!res.ok) throw new Error(await res.text());
      if (!res.body) throw new Error("Réponse du serveur vide.");
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      const onLine = (line) => {
        if (!line.trim()) return;
        const ev = JSON.parse(line);
        switch (ev.type) {
          case "checking": setDlFile("Vérification des fichiers..."); break;
          case "start": setDlFile("Préparation du téléchargement..."); break;
          case "file": setDlFile(ev.file || ""); break;
          case "progress":
            setDlFile(ev.file || "");
            if (ev.fileBytes && ev.fileSize) setDlPct(Math.min(100, (ev.fileBytes / ev.fileSize) * 100));
            break;
          case "complete": setDlPct(100); setDlFile(ev.message || "Téléchargement terminé."); break;
          case "error": throw new Error(ev.message || "Erreur de téléchargement.");
          default:
        }
      };
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop();
        lines.forEach(onLine);
      }
      if (buf.trim()) onLine(buf);
      setLstatus("loading"); setLmsg("Chargement du modèle...");
      worker.current.postMessage({ type: "load" });
    } catch (e) {
      setLerror(e.message || String(e));
      setLstatus("idle");
    }
  }

  /* ════════ GÉNÉRATION (serveur SSE ou worker local) ════════ */
  function stopGen() {
    if (!g.current.running) return;
    g.current.stop = true;
    toast("Arrêt…");
    try { g.current.ctrl && g.current.ctrl.abort(); } catch (e) {}
    if (engine === "local") worker.current && worker.current.postMessage({ type: "interrupt" });
    else fetch(API_BASE + "/stop", { method: "POST" }).catch(() => {});
  }

  async function startGen(convId, text, images, history) {
    const gs = { stop: false, ctrl: null, running: true };
    g.current = gs;
    setGen(true);
    const L = { convId, text, images, history, think: "", thinkOpen: true, thinkTs: 0, thinkSecs: 0, shown: "", phase: "wait", err: null };
    setLive({ ...L });

    let thinkText = "", content = "", pending = "", raf = null;
    const patch = (p) => { Object.assign(L, p); setLive({ ...L }); };
    const reveal = () => {
      if (pending.length) {
        const step = Math.max(2, Math.ceil(pending.length / 4));
        L.shown += pending.slice(0, step);
        pending = pending.slice(step);
        setLive({ ...L });
      }
      raf = pending.length ? requestAnimationFrame(reveal) : null;
    };
    const toTg = (obj) => {
      const job = telegramJob.current, sk = bridgeSocket.current;
      if (!job || !sk || sk.readyState !== WebSocket.OPEN) return;
      try { sk.send(JSON.stringify({ ...obj, id: job.id })); } catch (err) { /* ignore */ }
    };
    const replyToTelegram = (payload) => {
      toTg(payload);
      telegramJob.current = null;
    };
    const onThink = (tok) => {
      if (!L.thinkTs) L.thinkTs = performance.now();
      thinkText += tok;
      toTg({ type: "Umbrella:stream", phase: "thinking", token: String(tok || "") });
      patch({ phase: "think", think: thinkText });
    };
    const onContent = (tok) => {
      toTg({ type: "Umbrella:stream", phase: "answer", token: String(tok || "") });
      if (L.phase !== "answer") {
        const secs = L.thinkTs ? Math.max(1, Math.round((performance.now() - L.thinkTs) / 1000)) : 0;
        patch({ phase: "answer", thinkSecs: secs, thinkOpen: false });
      }
      content += tok;
      pending += tok;
      if (!raf) raf = requestAnimationFrame(reveal);
    };
    const patchConv = (fn) => setConvos((cs) => (cs[convId] ? { ...cs, [convId]: fn(cs[convId]) } : cs));
    const finish = (extra = {}) => {
      if (raf) { cancelAnimationFrame(raf); raf = null; }
      let c = content, t = thinkText;
      if (!c && t) { c = t; t = ""; }
      if (gs.stop) c += (c ? "\n\n" : "") + "*(génération arrêtée)*";
      if (!c) c = "*(réponse vide)*";
      const secs = L.thinkSecs || (L.thinkTs ? Math.max(1, Math.round((performance.now() - L.thinkTs) / 1000)) : 0);
      const bm = { id: uid(), role: "bot", c, think: t || undefined, thinkSecs: t && secs ? secs : undefined, thinkOpen: false, h: hh(), ...extra };
      const srcTxt = (extra.src || []).filter((x) => x && x.url).slice(0, 4).map((x) => "• " + x.title + "\n  " + x.url).join("\n");
      replyToTelegram({ type: "Umbrella:reply", text: c + (srcTxt ? "\n\nSources :\n" + srcTxt : ""), thinking: t, thinkSecs: secs });
      patchConv((cv) => ({ ...cv, msgs: [...cv.msgs, bm] }));
      setLive(null);
      if (latest.current.set.tts === "on" && c && !gs.stop) speak(c, toast);
    };
    const fail = (msg, offline) => {
      if (raf) { cancelAnimationFrame(raf); raf = null; }
      if (offline) {
        const off = demoReply(text);
        replyToTelegram({ type: "Umbrella:reply", text: off });
        setLive(null);
        patchConv((cv) => ({ ...cv, msgs: [...cv.msgs, { id: uid(), role: "bot", c: off, offline: true, h: hh() }] }));
        toast("Serveur injoignable — mode hors-ligne");
      } else { replyToTelegram({ type: "Umbrella:error", message: msg || "Erreur pendant la génération." }); patch({ err: msg }); }
    };

    try {
      if (engine === "local") {
        /* ── WebGPU : même protocole que App.jsx ── */
        // Historique envoyé au modèle : on retire les réponses « sans source » (souvent inventées, le modèle les
        // reprendrait comme des faits) avec leur question, et on garde seulement les derniers échanges.
        const messages = [];
        history.forEach((m) => {
          if (m.role !== "user" && m.src && m.src.length) { // réponse issue d'une recherche : on ne la rejoue pas au modèle
            if (messages.length && messages[messages.length - 1].role === "user") messages.pop();
            return;
          }
          messages.push({ role: m.role === "user" ? "user" : "assistant", content: m.c });
        });
        // Salutations, questions de connaissance : le modèle ne voit QUE le message courant (sinon « hey » rappelle l'ancienne question)
        const stateless = wantsFacts(text) || text.trim().length < 12 || /^(hey|salut|bonjour|bonsoir|coucou|hello|yo|merci|ok)\b/i.test(text.trim());
        if (stateless) messages.splice(0, Math.max(0, messages.length - 1));
        let checkpoint = "";
        if (!stateless && messages.length > 4) checkpoint = makeCheckpoint(messages.splice(0, messages.length - 4));
        while (messages.length > 1 && messages[0].role !== "user") messages.shift();
        // « Checkpoint » : rappel exact (sans résumé généré par le modèle, donc sans invention) des échanges plus anciens
        if (checkpoint && messages.length && messages[0].role === "user") messages[0] = { ...messages[0], content: "Échanges précédents :\n" + checkpoint + "\n---\n\n" + messages[0].content };
        // ── Mémoire durable : oubli / apprentissage explicites, puis faits utiles à cette question ──
        const memNs = String(convId).startsWith("telegram:") ? "tg:" + String(convId).slice(9) : "local";
        const fgc = memForgetCmd(text);
        if (fgc) {
          if (fgc.all) { const n = memFacts(memNs).length; memRemove(memNs, memFacts(memNs).map((f) => f.id)); content = n ? "🗑 Mémoire effacée (" + n + " fait" + (n > 1 ? "s" : "") + ")." : "Ma mémoire est déjà vide."; }
          else { const n = memForget(memNs, fgc.q); content = n < 0 ? "Précisez ce que je dois oublier, par exemple « oublie que j'aime le thé »." : n ? "🗑 J'ai oublié " + n + " fait" + (n > 1 ? "s" : "") + " correspondant à « " + fgc.q.trim().slice(0, 60) + " »." : "Je n'ai rien trouvé à oublier à ce sujet."; }
          finish(); return;
        }
        const lrn = memExtract(text);
        if (lrn) {
          const r = memAdd(memNs, lrn.text, lrn.cat);
          if (text.length < 140 && !/\?/.test(text)) {
            content = lrn.name ? "Enchanté " + lrn.name + " ! 🧠 Je m'en souviendrai." : "🧠 " + (r.status === "déjà connu" ? "Je le savais déjà" : r.status === "remplacé" ? "C'est mis à jour" : "C'est noté") + " : " + lrn.text + "\n\n_Dites « oublie … » pour l'effacer._";
            finish(); return;
          }
          toast("🧠 Mémorisé : " + lrn.text.slice(0, 60));
        }
        // Exercice d'algèbre linéaire (« f(x,y,z)=(…) ») : résolu exactement par l'outil, sans passer par le modèle
        const laRes = (() => { try { return linAlgSolve(text); } catch (e) { console.info("[Umbrella] algèbre linéaire :", e && e.message); return null; } })();
        if (laRes) { content = laRes; finish({ src: [{ title: "Calcul exact — algèbre linéaire (arithmétique rationnelle, sans le modèle)" }] }); return; }
        const memSel = memSelect(memNs, text);
        let memCtx = memSel.length ? memBlock(memSel) : "";
        const memRec = memNs === "local" ? memRecall(latest.current.convos, convId, text) : "";
        if (memRec) memCtx += (memCtx ? "\n" : "") + memRec;
        if (memSel.length) memUse(memNs, memSel.map((f) => f.id));
        const withMem = (arr) => { if (memCtx && arr.length) arr[arr.length - 1] = { ...arr[arr.length - 1], content: memCtx + "\n\n" + arr[arr.length - 1].content }; };
        let srcs, ctxText = "", directMode = false, calcHeader = "";
        // Courte génération sans réflexion (décision de recherche, expression à calculer) ; s'arrête à la fin de la 1re ligne
        const askModel = (system, user, maxTokens) => new Promise((resolve, reject) => {
          let acc = "";
          localH.current = {
            update: (d) => { acc += d.output || ""; if (/\S\s*\n/.test(acc)) worker.current.postMessage({ type: "interrupt" }); },
            complete: () => { localH.current = null; resolve(acc); },
            error: (m) => { localH.current = null; reject(new Error(m)); },
          };
          worker.current.postMessage({ type: "generate", data: { mode: "decide", maxTokens, messages: [{ role: "system", content: system }, { role: "user", content: user }] } });
        });
        if (USE_CONTEXT_SERVER && latest.current.set.web !== "off" && messages.length) {
          // Seule règle côté navigateur : une opération arithmétique pure est calculée tout de suite (exacte, sans modèle)
          const quick = mathTry(text);
          if (quick) {
            content = `**${quick.expr.replace(/\*/g, " × ")} = ${quick.result}**`;
            finish({ src: [{ title: "Calcul exact — sans passer par le modèle" }] });
            return;
          }
          const lastU = messages[messages.length - 1];
          const q0 = lastU.content;
          // Le serveur décide (classement), cherche, lit les pages et renvoie un contexte prêt : le modèle ne décide de rien
          let srv = null;
          const slow = setTimeout(() => toast("🔎 Recherche et lecture des pages…"), 700);
          try {
            const r = await fetch("/__web/context?q=" + encodeURIComponent(q0.slice(0, 1500)), { signal: AbortSignal.timeout(CONTEXT_TIMEOUT) });
            if (r.ok) srv = await r.json(); else console.info("[Umbrella] /__web/context HTTP " + r.status + " → repli sur les règles locales");
          } catch (e) { console.info("[Umbrella] serveur de contexte indisponible (" + (e && e.message) + ") → repli sur les règles locales"); }
          clearTimeout(slow);
          if (srv && srv.type) {
            console.info("[Umbrella] type :", srv.type, "| requêtes :", srv.queries, "| pages lues :", srv.pagesRead, "| " + srv.ms + " ms", srv.errors && srv.errors.length ? "| erreurs : " + srv.errors.join(" ; ") : "");
            const runGen = (msgs, mode, maxTokens) => new Promise((resolve, reject) => {
              localH.current = {
                update: (d) => { setTps(d.tps || 0); if (d.state === "thinking") onThink(d.output); else onContent(d.output); },
                complete: () => { localH.current = null; resolve(); },
                error: (m) => { localH.current = null; reject(new Error(m)); },
              };
              worker.current.postMessage({ type: "generate", data: { messages: msgs, mode, maxTokens } });
            });
            if (srv.type === "bavardage") {            // discussion : pas de recherche, réponse normale avec réflexion
              withMem(messages);
              await runGen(messages);
              finish();
              return;
            }
            let calc = null;
            if (srv.type === "exercice" && !gs.stop) {
              toast("🧮 Calcul exact en cours…");
              for (const mk of [calcPrompt, calcPrompt2]) {
                const rawC = await askModel(CALC_SYSTEM, mk(q0.slice(0, 400)), 90);
                const mm = /CALCUL\s*:\s*([^\n]+)/i.exec(rawC) || (mk === calcPrompt2 ? /^\s*([^\n]+)/.exec(rawC) : null);
                const r2 = mm ? evalSafe(mm[1]) : null;
                const ok = !!r2 && exprMatchesQuestion(r2.expr, q0);
                console.info("[Umbrella] expression du modèle :", JSON.stringify(String(rawC).trim()), "→", r2 ? r2.num : "échec", ok ? "(validée)" : "(rejetée)");
                if (ok) { calc = r2; break; }
              }
            }
            const hasCtx = !!(srv.context && srv.context.length > 20);
            const sources = [...(srv.sources || [])];
            if (calc) sources.push({ title: "Calcul exact : " + calc.expr });
            if (gs.stop) { finish(); return; }
            if (!hasCtx && !calc) {
              content = "Je n'ai trouvé aucune source fiable pour répondre à cette question, et je préfère ne pas inventer de réponse. Vérifiez la connexion internet, reformulez avec plus de précisions, ou ajoutez l'information à la base de documents (kb/index.json).";
              finish({ src: [{ title: "Aucune source trouvée" }] });
              return;
            }
            const role = srv.type === "faits" && hasCtx ? missingRole(q0, srv.context) : null;
            if (role) {
              content = "Les sources consultées ne précisent pas cette information (« " + role + " » n'y figure pas). Ouvrez les liens ci-dessous ou consultez une source officielle.";
              finish({ src: sources });
              return;
            }
            const quote = srv.type === "faits" && hasCtx ? roleQuote(q0, srv.context) : null;
            if (quote) {
              content = "D'après les sources consultées :\n\n" + quote.map((x) => "> " + x).join("\n\n") + "\n\n_(Citation directe : pour une fonction actuelle, vérifiez la date de la page.)_";
              finish({ src: sources });
              return;
            }
            const resTxt = calc ? fmtNum(calc.num) : "";
            lastU.content = (hasCtx ? "Sources :\n" + srv.context + "\n" : "") +
              (calc ? "Un outil de calcul exact a évalué " + calc.expr + " et obtenu " + resTxt + " (unités SI). Utilise exactement ce résultat.\n" : "") +
              "Question : " + q0 + "\nRéponds en français, d'après les sources" + (calc ? " et le calcul" : "") + ", en 2 à 4 phrases factuelles. Ne commente pas les sources et ne répète pas la question. Si le nom désigne plusieurs personnes ou choses différentes dans les sources, présente chacune en une phrase.";
            if (calc) onContent("**Résultat exact (calculé par l'outil) : " + resTxt + "**\n\n");
            await runGen(messages, "direct", srv.entity && !calc ? 220 : undefined);
            const bad = unsupportedNames(content, q0 + " " + (srv.context || "") + " " + resTxt);
            if (bad.length) sources.push({ title: "⚠ À vérifier : " + bad.map((b) => "« " + b + " »").join(", ") + " n'apparaît pas dans les sources" });
            finish(sources.length ? { src: sources } : {});
            return;
          }
        }
        try {
          const web = latest.current.set.web;
          if (web !== "off") toast("🔎 Recherche d'informations…");
          let ctx = await buildContext(text, web);
          let decided = false;
          if (!ctx && web !== "off" && !wantsFacts(text) && !isProblem(text) && text.trim().length >= 8 && !/```/.test(text)) {
            // Aucune règle ne s'applique : le modèle décide lui-même s'il lui manque une information
            const raw = await askModel(DECIDE_SYSTEM, decidePrompt(text.trim().slice(0, 300)), 40);
            const wanted = parseDecision(raw);
            console.info("[Umbrella] décision du modèle :", JSON.stringify(raw.trim()), "→", wanted || "pas de recherche");
            if (wanted && !gs.stop) {
              decided = true;
              toast("🔎 Le modèle cherche : « " + wanted + " »");
              ctx = await buildContext(text, web, wanted);
              if (!ctx && hasProper(text)) ctx = await buildContext(text, web, cleanQuery(text) || text); // 2e essai : requête déduite de la question
            }
          }
          let calc = null;
          if (!ctx && isProblem(text) && !gs.stop) {
            toast("🧮 Calcul exact en cours…");
            // 1re tentative avec exemples ; si l'expression recopie l'exemple (nombres absents de l'énoncé), 2e tentative sans exemples
            for (const mk of [calcPrompt, calcPrompt2]) {
              const rawC = await askModel(CALC_SYSTEM, mk(text.trim().slice(0, 400)), 90);
              const mm = /CALCUL\s*:\s*([^\n]+)/i.exec(rawC) || (mk === calcPrompt2 ? /^\s*([^\n]+)/.exec(rawC) : null);
              const r = mm ? evalSafe(mm[1]) : null;
              const ok = !!r && exprMatchesQuestion(r.expr, text);
              console.info("[Umbrella] expression du modèle :", JSON.stringify(rawC.trim()), "→", r ? r.num : "échec", ok ? "(validée)" : "(rejetée : nombres absents de l'énoncé)");
              if (ok) { calc = r; break; }
            }
          }
          const last = messages.length && messages[messages.length - 1].role === "user" ? messages[messages.length - 1] : null;
          if (ctx && ctx.direct) {
            // Calcul : réponse exacte immédiate, le modèle (peu fiable en arithmétique) n'est pas sollicité
            content = ctx.direct;
            finish({ src: ctx.sources });
            return;
          }
          const role = ctx && !ctx.direct ? missingRole(text, ctx.context) : null;
          if (role) {
            content = "Les sources consultées ne précisent pas cette information (« " + role + " » n'y figure pas). Ouvrez les liens ci-dessous ou consultez une source officielle.";
            finish({ src: ctx.sources });
            return;
          }
          if (last && calc) {
            // Le calcul est fait par l'app (exact) ; le modèle n'explique que la méthode, sans réflexion
            const resTxt = fmtNum(calc.num);
            last.content = text + "\n\nUn outil de calcul exact a évalué " + calc.expr + " et obtenu " + resTxt + " (unités SI). Explique brièvement la méthode et conclus avec exactement ce résultat.";
            calcHeader = "**Résultat exact (calculé par l'outil) : " + resTxt + "**\n\n";
            srcs = [{ title: "Calcul exact : " + calc.expr }];
            directMode = true;
          } else if (last && ctx) {
            // Consigne courte et positive : un petit modèle se perd dans les interdictions (il les prend pour des règles sur la réponse)
            // Prompt minimal : plus on lui donne de règles, plus sa réflexion les récite en boucle au lieu de répondre
            last.content = "Extraits d'une encyclopédie :\n" + ctx.context + "\nQuestion : " + last.content + "\nRéponds brièvement d'après les extraits.";
            srcs = ctx.sources;
            directMode = true; // sources fournies : pas de réflexion, on répond tout de suite
            ctxText = ctx.context + " " + text;
          } else if (last && web !== "off" && (wantsFacts(text) || decided) && (FRESH.test(text) || hasProper(text) || decided)) {
            // Personne / lieu / fait d'actualité SANS source : un petit modèle inventerait un nom → on ne le sollicite pas
            content = "Je n'ai trouvé aucune source fiable pour répondre à cette question, et je préfère ne pas inventer de réponse. Vérifiez la connexion internet, reformulez avec plus de précisions, ou ajoutez l'information à la base de documents (kb/index.json).";
            finish({ src: [{ title: "Aucune source trouvée" }] });
            return;
          } else if (last && web !== "off" && wantsFacts(text)) {
            last.content = last.content + "\nRéponds en 2 phrases maximum. Si tu n'es pas sûr, dis « je ne suis pas sûr ».";
            srcs = [{ title: "Aucune source trouvée — réponse issue des connaissances du modèle, à vérifier" }];
          }
        } catch (e) { /* la recherche ne doit jamais bloquer la réponse */ }
        if (gs.stop) { finish(); return; }
        if (calcHeader) onContent(calcHeader);
        if (!ctxText && !calcHeader) withMem(messages); // jamais en présence de sources : le contexte reste réservé aux documents
        await new Promise((resolve, reject) => {
          localH.current = {
            update: (d) => {
              setTps(d.tps || 0);
              if (d.state === "thinking") onThink(d.output); else onContent(d.output);
            },
            complete: () => resolve(),
            error: (m) => reject(new Error(m)),
          };
          worker.current.postMessage({ type: "generate", data: { messages, mode: directMode ? "direct" : undefined } });
        });
        localH.current = null;
        if (srcs && ctxText) {
          const bad = unsupportedNames(content, ctxText);
          if (bad.length) srcs = [...srcs, { title: "⚠ À vérifier : " + bad.map((b) => "« " + b + " »").join(", ") + " n'apparaît pas dans les sources" }];
        }
        finish(srcs && srcs.length ? { src: srcs } : {});
      } else {
        /* ── Serveur Flask + SSE (ex Umbrella.html › streamServer) ── */
        gs.ctrl = new AbortController();
        let killTimer = null;
        const armKill = () => {
          clearTimeout(killTimer);
          killTimer = setTimeout(() => {
            gs.stop = true;
            toast("Aucune réponse du serveur — génération interrompue");
            try { gs.ctrl.abort(); } catch (e) {}
            fetch(API_BASE + "/stop", { method: "POST" }).catch(() => {});
          }, IDLE_MS);
        };
        armKill();
        try {
          const serverId = convos[convId] && convos[convId].serverId;
          const res = await fetch(API_BASE + "/stream", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message: text, think: thinking, conversation_id: serverId || null, images, user_name: username || undefined }),
            signal: gs.ctrl.signal,
          });
          if (!res.ok || !res.body) {
            let msg = "Réponse serveur invalide (statut " + res.status + ")";
            try { const j = await res.json(); if (j && j.error) msg = j.error; } catch (e) {}
            const er = new Error(msg); er.server = true; throw er;
          }
          const reader = res.body.getReader();
          const dec = new TextDecoder();
          let buffer = "";
          for (;;) {
            const { done, value } = await reader.read();
            armKill();
            if (done) break;
            buffer += dec.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop();
            for (const line of lines) {
              if (!line.startsWith("data: ")) continue;
              let p; try { p = JSON.parse(line.slice(6)); } catch (e) { continue; }
              if (p.type === "meta") patchConv((cv) => ({ ...cv, serverId: p.conversation_id }));
              else if (p.type === "think") onThink(p.token);
              else if (p.type === "content") onContent(p.token);
              else if (p.type === "error") { content = "Erreur : " + (p.message || "inconnue"); pending = ""; L.shown = content; setLive({ ...L }); }
            }
          }
          finish();
        } finally { clearTimeout(killTimer); }
      }
    } catch (e) {
      localH.current = null;
      if (e && e.name === "AbortError" && gs.stop) finish();
      else if (engine === "server" && !(e && e.server) && !demoReply(text).startsWith("Bonne question")) fail("", true);
      else fail((e && e.server) || engine === "local" ? e.message : "[503 ERROR]  Connexion au serveur impossible. Échec de la communication avec Umbrella. Une erreur inattendue est survenue lors de l'exécution de l'opération.");
    } finally {
      gs.running = false;
      setGen(false);
    }
  }

  /* ════════ ACTIONS ════════ */
  function newConv() {
    const id = uid();
    setConvos((cs) => ({ ...cs, [id]: { id, title: "Nouvelle conversation", created: Date.now(), msgs: [], draft: "" } }));
    setActive(id); setInput(""); setAtts([]); setSideOpen(false);
    setTimeout(() => inRef.current && inRef.current.focus(), 0);
  }
  function openConv(id) { if (id === active) { setSideOpen(false); return; } setActive(id); setInput(convos[id].draft || ""); setSideOpen(false); }

  async function send() {
    const t = input.trim();
    if ((!t && !atts.length) || gen || !cur) return;
    if (engine === "local" && lstatus !== "ready") { toast("Chargez d'abord le modèle local"); return; }
    const imgs = atts.filter((a) => a.dataUrl).map((a) => a.dataUrl);
    const m = { id: uid(), role: "user", c: t, atts: atts.filter((a) => !a.dataUrl).map((a) => a.name), imgs, h: hh() };
    const history = [...cur.msgs, m];
    setConvos((cs) => ({ ...cs, [cur.id]: { ...cs[cur.id], msgs: history, title: cs[cur.id].title === "Nouvelle conversation" && t ? t.slice(0, 40) + (t.length > 40 ? "…" : "") : cs[cur.id].title, draft: "" } }));
    setInput(""); setAtts([]);
    startGen(cur.id, t, imgs, history);
  }
  function regen() {
    if (gen || !cur) return;
    let i = cur.msgs.length;
    while (i > 0 && cur.msgs[i - 1].role === "bot") i--;
    const history = cur.msgs.slice(0, i);
    const lastU = [...history].reverse().find((m) => m.role === "user");
    if (!lastU) return;
    setConvos((cs) => ({ ...cs, [cur.id]: { ...cs[cur.id], msgs: history } }));
    startGen(cur.id, lastU.c, lastU.imgs || [], history);
  }
  function retry() {
    if (!live) return;
    const { convId, text, images, history } = live;
    startGen(convId, text, images, history);
  }
  function editMsg(id) {
    if (gen) { toast("Arrêtez d'abord la génération"); return; }
    const i = cur.msgs.findIndex((x) => x.id === id);
    if (i < 0) return;
    const m = cur.msgs[i];
    setInput(m.c);
    setAtts((m.imgs || []).map((u, k) => ({ name: "image-" + (k + 1) + ".jpg", dataUrl: u })));
    setConvos((cs) => ({ ...cs, [cur.id]: { ...cs[cur.id], msgs: cs[cur.id].msgs.slice(0, i) } }));
    toast("Message prêt à être modifié");
    setTimeout(() => inRef.current && inRef.current.focus(), 0);
  }
  const copy = (t) => { navigator.clipboard.writeText(t); toast("Copié"); };
  const setFb = (id, v) => {
    setConvos((cs) => ({ ...cs, [cur.id]: { ...cs[cur.id], msgs: cs[cur.id].msgs.map((m) => (m.id === id ? { ...m, fb: v } : m)) } }));
    toast(v === 1 ? "Merci !" : "Noté — désolé");
  };
  const toggleThink = (id) =>
    setConvos((cs) => ({ ...cs, [cur.id]: { ...cs[cur.id], msgs: cs[cur.id].msgs.map((m) => (m.id === id ? { ...m, thinkOpen: !m.thinkOpen } : m)) } }));
  const toggleLiveThink = () => setLive((l) => (l ? { ...l, thinkOpen: !l.thinkOpen } : l));

  function togglePin(c) { setConvos((cs) => ({ ...cs, [c.id]: { ...c, pinned: !c.pinned } })); toast(c.pinned ? "Désépinglée" : "Épinglée"); }
  function renameConv(c) {
    const t = prompt("Renommer :", c.title);
    if (t && t.trim()) { setConvos((cs) => ({ ...cs, [c.id]: { ...c, title: t.trim() } })); toast("Renommée"); }
  }
  function deleteConv(c) {
    if (!confirm("Supprimer « " + c.title + " » ?")) return;
    const rest = { ...convos }; delete rest[c.id];
    const ids = Object.keys(rest);
    if (!ids.length) {
      const id = uid();
      rest[id] = { id, title: "Nouvelle conversation", created: Date.now(), msgs: [], draft: "" };
      ids.push(id);
    }
    setConvos(rest);
    if (active === c.id) { setActive(ids[0]); setInput(rest[ids[0]].draft || ""); }
    toast("Supprimée");
  }

  /* ── Pièces jointes ── */
  async function addFiles(list) {
    const add = [];
    let nImg = atts.filter((a) => a.dataUrl).length;
    for (const f of list) {
      if (f.type.startsWith("image/")) {
        if (nImg >= 4) { toast("4 images maximum par message"); continue; }
        try { add.push({ name: f.name || "image.png", dataUrl: await fileToDataUrl(f) }); nImg++; } catch (e) { toast("Image illisible"); }
      } else add.push({ name: f.name });
    }
    setAtts((a) => [...a, ...add]);
  }
  function pickFiles() {
    const i = document.createElement("input");
    i.type = "file"; i.multiple = true;
    i.onchange = () => addFiles(i.files);
    i.click();
  }

  /* ── Dictée ── */
  const SR = typeof window !== "undefined" && (window.SpeechRecognition || window.webkitSpeechRecognition);
  function toggleMic() {
    if (recRef.current) { recRef.current.stop(); return; }
    if (!SR) { toast("Dictée non supportée"); return; }
    const r = new SR();
    r.lang = "fr-FR"; r.continuous = true; r.interimResults = true;
    r.onresult = (e) => { let s = ""; for (const x of e.results) s += x[0].transcript; setInput(s); };
    r.onend = () => { recRef.current = null; setRec(false); };
    r.onerror = (e) => {
      recRef.current = null; setRec(false);
      const msgs = {
        network: "Moteur vocal Google injoignable — vérifiez votre connexion, ou testez la version hébergée en HTTPS.",
        "not-allowed": "Accès au micro refusé — autorisez-le dans les réglages du navigateur.",
        "service-not-allowed": "Service de reconnaissance vocale bloqué sur ce navigateur.",
        "no-speech": "Aucune voix détectée.", "audio-capture": "Aucun micro détecté.",
      };
      if (e.error !== "aborted") toast(msgs[e.error] || `Dictée interrompue (${e.error})`);
    };
    recRef.current = r; setRec(true); toast("🎙 J’écoute…");
    r.start();
  }

  /* ── Export / import ── */
  function exportMd() {
    if (!cur || !cur.msgs.length) return toast("Rien à exporter");
    let out = `# ${cur.title}\n\n> Umbrella · export du ${new Date().toLocaleString("fr-FR")}\n\n`;
    for (const m of cur.msgs) out += `**${m.role === "user" ? "Vous" : "Umbrella"}**\n\n${m.c}\n\n---\n\n`;
    download(cur.title.replace(/[^a-z0-9]/gi, "_") + ".md", out, "text/markdown");
    toast("Export .md téléchargé");
  }
  function exportJson() {
    if (!cur) return toast("Aucune conversation");
    download(cur.title.replace(/[^a-z0-9]/gi, "_") + ".json", JSON.stringify(cur, null, 2), "application/json");
    toast("Export .json téléchargé");
  }
  function exportPdf() {
    if (!cur || !cur.msgs.length) return toast("Rien à exporter");
    const w = window.open("", "_blank");
    if (!w) return toast("Autorisez les pop-ups pour exporter en PDF");
    let body = "";
    for (const m of cur.msgs) body += `<div class="m"><div class="who">${m.role === "user" ? esc(username || "Vous") : "Umbrella"}</div><div class="c">${md(m.c)}</div></div>`;
    w.document.write(`<!DOCTYPE html><html lang="fr"><head><meta charset="UTF-8"><title>${esc(cur.title)}</title><style>
      body{font-family:Georgia,'Iowan Old Style',serif;color:#241a08;max-width:720px;margin:40px auto;padding:0 24px;line-height:1.65}
      h1{font-size:20px;border-bottom:2px solid #d4af37;padding-bottom:10px;margin-bottom:22px}
      .m{margin-bottom:18px}.who{font-weight:700;color:#a8842c;font-size:12.5px;letter-spacing:.4px;text-transform:uppercase;margin-bottom:4px}
      .c{font-size:14px}pre{background:#f3ecd9;padding:10px 12px;border-radius:8px;overflow-x:auto}code{font-family:monospace}.copier,.lang{display:none}
    </style></head><body><h1>✦ ${esc(cur.title)}</h1>${body}</body></html>`);
    w.document.close(); w.focus();
    setTimeout(() => w.print(), 300);
  }
  function importJson() {
    const i = document.createElement("input");
    i.type = "file"; i.accept = ".json";
    i.onchange = () => {
      const f = i.files[0]; if (!f) return;
      const fr = new FileReader();
      fr.onload = () => {
        try {
          const d = JSON.parse(fr.result);
          if (!Array.isArray(d.msgs)) throw 0;
          const id = uid();
          setConvos((cs) => ({ ...cs, [id]: { ...d, id, created: d.created || Date.now(), title: d.title || "Importée" } }));
          setActive(id); setInput("");
          toast("Importée ✦");
        } catch (e) { toast("JSON invalide"); }
      };
      fr.readAsText(f);
    };
    i.click();
  }

  function submitName(skip) {
    setUsername(skip ? "Utilisateur" : nameDraft.trim() || "Utilisateur");
    setTimeout(() => inRef.current && inRef.current.focus(), 50);
  }
  useEffect(() => { if (!username) setTimeout(() => nameRef.current && nameRef.current.focus(), 350); }, [username]);

  /* ── Raccourcis clavier ── */
  latest.current = { set, gen, stopGen, newConv, modal, convos };
  useEffect(() => {
    const onKey = (e) => {
      const m = e.ctrlKey || e.metaKey;
      const k = (e.key || "").toLowerCase();
      if (m && k === "k") { e.preventDefault(); setSideOpen(true); document.getElementById("Umbrella-q")?.focus(); }
      else if (m && k === "n") { e.preventDefault(); latest.current.newConv(); }
      else if (m && e.key === "/") { e.preventDefault(); setModal("keys"); }
      else if (e.key === "Escape") {
        if (latest.current.gen && !latest.current.modal) latest.current.stopGen();
        setModal(null); setLb(null); setSideOpen(false);
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  /* ════════ RENDU ════════ */
  const list = useMemo(() => {
    const s = q.toLowerCase();
    let cs = Object.values(convos).sort((a, b) => (!!b.pinned - !!a.pinned) || b.created - a.created);
    if (s) cs = cs.filter((c) => c.title.toLowerCase().includes(s) || c.msgs.some((m) => m.c.toLowerCase().includes(s)));
    return cs;
  }, [convos, q]);

  const setS = (patch) => setSet((s) => ({ ...s, ...patch }));
  const hasMsgs = cur && cur.msgs.length > 0;
  const showHome = !hasMsgs && !live;
  const localNotReady = engine === "local" && lstatus !== "ready";
  const footTag = engine === "local"
    ? lstatus === "ready" ? `Umbrella s'est chargée correctement commencez à discuter !${tps ? " · " + tps.toFixed(1) + " tok/s" : ""}` : "Umbrella (non chargé) cliquez sur le bouton ci dessus"
    : serverOK ? "Umbrella s'est chargée correctement " : serverOK === false ? "Umbrella est une IA et peut commettre des erreurs. " : "Umbrella · istant local";

  let lastGrp = "";

  return (
    <>
      <style>{CSS}</style>
      <div className="app">
        <aside className={"side" + (sideOpen ? " open" : "")}>
          <div className="side-top">
            <div className="brand"><span className="spark">✦</span>Umbrella</div>
            <button className="btn btn-gold new-chat" onClick={newConv}>＋ Nouvelle conversation</button>
            <div className="search">
              <span style={{ color: "var(--muted)" }}>⌕</span>
              <input id="Umbrella-q" type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Rechercher… (Ctrl+K)" aria-label="Rechercher" />
            </div>
          </div>
          <div className="clist scrollbar-thin" role="list">
            {!list.length && <div style={{ color: "var(--muted)", fontSize: 12.5, padding: 16, textAlign: "center" }}>Aucune conversation</div>}
            {list.map((c) => {
              const gname = groupOf(c);
              const head = gname !== lastGrp ? ((lastGrp = gname), <div className="grp" key={"g" + gname}>{gname}</div>) : null;
              return (
                <React.Fragment key={c.id}>
                  {head}
                  <div className={"citem" + (c.id === active ? " on" : "") + (c.pinned ? " pinned" : "")} tabIndex={0} role="listitem"
                    onClick={() => openConv(c.id)} onKeyDown={(e) => e.key === "Enter" && openConv(c.id)}>
                    <span className="t">{c.title}</span>
                    <span className="x" title={c.pinned ? "Désépingler" : "Épingler"} onClick={(e) => { e.stopPropagation(); togglePin(c); }}>📌</span>
                    <span className="x" title="Supprimer" onClick={(e) => { e.stopPropagation(); deleteConv(c); }}>🗑</span>
                    <span className="x" title="Renommer" onClick={(e) => { e.stopPropagation(); renameConv(c); }}>✏</span>
                  </div>
                </React.Fragment>
              );
            })}
          </div>
          <div className="side-foot">
            <button className="btn" onClick={importJson}>⬆ Importer</button>
            <button className="btn" onClick={() => setModal("set")}>⚙ Réglages</button>
          </div>
        </aside>
        <div className={"scrim" + (sideOpen ? " show" : "")} onClick={() => setSideOpen(false)} />

        <main className="main">
          <header className="head">
            <button className="icon-b hamb" aria-label="Menu" onClick={() => setSideOpen(true)}>☰</button>
            <div style={{ flex: 1 }} />
            <button className="icon-b" title="Exporter (.md)" onClick={exportMd}>⬇</button>
            <button className="icon-b" title="Exporter (PDF)" onClick={exportPdf}>🖨</button>
            <button className="icon-b" title="Raccourcis (Ctrl+/)" onClick={() => setModal("keys")}>⌨</button>
            <button className="icon-b" title="Réglages" onClick={() => setModal("set")}>⚙</button>
          </header>

          <div className="chat scrollbar-thin" ref={chatRef}
            onScroll={(e) => { const el = e.currentTarget; setJump(el.scrollHeight - el.scrollTop - el.clientHeight > 320); }}>
            {showHome && (
              <div className="home">
                <h1 className="text-balance">Comment puis-je vous aidez aujourd'hui ?</h1>
                <p className="sub"><strong><em>.</em></strong></p>
                {engine === "local" && (
                  <div className="engine glass">
                    {lstatus === "nogpu" && <p>WebGPU indisponible sur ce navigateur{lerror ? " — " + lerror : ""}. Utilisez Chrome/Edge récent.</p>}
                    {(lstatus === "off" || lstatus === "checking") && <p>Vérification de WebGPU…</p>}
                    {lstatus === "idle" && (
                      <>
                        <h3><BrainIcon size={18} /> Umbrella-2.5 Thinker</h3>
                        <p>Note: Assurer d'avoir une version récente de WebGPU</p>
                        {lerror && <p className="err">⚠ {lerror}</p>}
                        <button className="btn btn-gold" onClick={loadLocalModel}>Cliquer ici pour Charger le modèle</button>
                      </>
                    )}
                    {lstatus === "downloading" && (
                      <><p>Vérification d'Umbrella... Certains fichiers sont manquants. Réparation et téléchargement du modèle…</p><Progress text={dlFile} percentage={dlPct} /></>
                    )}
                    {lstatus === "loading" && <><div className="spin" /><p>{lmsg || "Chargement…"}</p><p className="mut">Initialisation de WebGPU…</p></>}
                  </div>
                )}
              </div>
            )}
            <div className="thread">
              {cur && cur.msgs.map((m) =>
                m.role === "user"
                  ? <UserMsg key={m.id} m={m} onEdit={editMsg} onCopy={copy} onZoom={setLb} />
                  : <BotMsg key={m.id} m={m} busy={gen} onCopy={copy} onRegen={regen} onFb={setFb} onSpeak={(t) => speak(t, toast)} onToggleThink={toggleThink} />
              )}
              {live && live.convId === active && <LiveMsg live={live} onToggleThink={toggleLiveThink} onRetry={retry} />}
            </div>
          </div>
          <button className={"jump-b" + (jump ? " show" : "")} aria-label="Descendre"
            onClick={() => chatRef.current && chatRef.current.scrollTo({ top: chatRef.current.scrollHeight, behavior: "smooth" })}>↓</button>

          <div className="comp-wrap">
            <div className={"comp" + (dropOn ? " drop-on" : "")}
              onDragEnter={(e) => { e.preventDefault(); setDropOn(true); }}
              onDragOver={(e) => { e.preventDefault(); setDropOn(true); }}
              onDragLeave={(e) => { e.preventDefault(); setDropOn(false); }}
              onDrop={(e) => { e.preventDefault(); setDropOn(false); if (e.dataTransfer.files.length) addFiles(e.dataTransfer.files); }}>
              <div className={"att-bar" + (atts.length ? " show" : "")}>
                {atts.map((a, i) => (
                  <span className="att-chip" key={i}>
                    {a.dataUrl ? <img src={a.dataUrl} alt="" /> : "📎"} {a.name}{" "}
                    <span className="rm" title="Retirer" onClick={() => setAtts((x) => x.filter((_, k) => k !== i))}>✕</span>
                  </span>
                ))}
              </div>
              <div className="comp-row">
                <button className="cbtn" title={visionOK ? "Joindre un fichier" : "Le modèle chargé ne comprend pas les images."} onClick={pickFiles}>📎</button>
                <button className={"cbtn" + (thinking ? " think-on" : "")} title="Mode réflexion (raisonnement visible)"
                  onClick={() => { setThinking(!thinking); toast(!thinking ? "🧠 Mode réflexion activé" : "Mode réflexion désactivé"); }}><BrainIcon size={16} /></button>
                <button className={"cbtn" + (set.web !== "off" ? " web-on" : "")} aria-pressed={set.web !== "off"}
                  title={set.web !== "off" ? "Recherche web activée (cliquer pour revenir au modèle seul)" : "Activer la recherche web"}
                  onClick={() => { const on = set.web === "off"; setS({ web: on ? "auto" : "off" }); toast(on ? "🌐 Recherche web activée" : "Recherche web désactivée — modèle seul"); }}>🌐</button>
                <textarea ref={inRef} rows={1} value={input} placeholder="Message Umbrella…" aria-label="Message"
                  onChange={(e) => setInput(e.target.value)}
                  onPaste={(e) => { const fs = [...(e.clipboardData?.files || [])].filter((f) => f.type.startsWith("image/")); if (fs.length) { e.preventDefault(); addFiles(fs); } }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
                    else if (e.key === "ArrowUp" && !input && !gen && !atts.length && cur) {
                      const u = [...cur.msgs].reverse().find((m) => m.role === "user");
                      if (u) { e.preventDefault(); editMsg(u.id); }
                    }
                  }} />
                {SR && <button className={"cbtn" + (rec ? " rec" : "")} title="Dicter (Web Speech)" onClick={toggleMic}>🎙</button>}
                <button className={"send" + (gen ? " stop" : "")} aria-label={gen ? "Arrêter" : "Envoyer"}
                  disabled={!gen && ((!input.trim() && !atts.length) || localNotReady)}
                  onClick={() => (gen ? stopGen() : send())}>
                  {gen ? <StopIcon size={16} /> : <ArrowRightIcon size={16} />}
                </button>
              </div>
            </div>
            <div className="comp-foot">
              <span className="model-tag">{footTag}</span>
              <span>{input.length ? input.length + " car." : ""}</span>
            </div>
          </div>
        </main>
      </div>

      <div className={"toast" + (toastOn ? " show" : "")} role="status">{toastMsg}</div>

      {/* Réglages */}
      <div className={"ov" + (modal === "set" ? " show" : "")} onClick={(e) => e.target === e.currentTarget && setModal(null)}>
        <div className="modal">
          <h3>⚙ Réglages</h3>
          <div className="orow"><span>Thème</span><div className="sws">
            {THEMES.map(([t, title, bg]) => (
              <span key={t} className={"sw" + (set.theme === t ? " on" : "")} title={title} style={{ background: bg }}
                onClick={() => { setS({ theme: t }); toast("Thème : " + t); }} />
            ))}
          </div></div>
          <div className="orow"><span>Taille du texte</span><input type="range" min="13" max="19" value={set.fs} aria-label="Taille du texte" onChange={(e) => setS({ fs: +e.target.value })} /></div>
          <div className="orow"><span>Largeur</span>
            <select value={set.width} onChange={(e) => setS({ width: e.target.value })}>
              <option value="720px">Étroite</option><option value="780px">Normale</option><option value="1000px">Large</option>
            </select></div>
          <div className="orow"><span>Animations</span>
            <select value={set.anim} onChange={(e) => setS({ anim: e.target.value })}><option value="on">Activées</option><option value="off">Désactivées</option></select></div>
          <div className="orow"><span>Lecture vocale auto</span>
            <select value={set.tts} onChange={(e) => setS({ tts: e.target.value })}><option value="off">Désactivée</option><option value="on">Activée</option></select></div>
          <div className="orow"><span>Recherche (Wikipédia / documents)</span>
            <select value={set.web || "auto"} onChange={(e) => setS({ web: e.target.value })}><option value="auto">Automatique</option><option value="off">Désactivée</option></select></div>
          {HAS_SERVER && <div className="orow"><span>Moteur</span>
            <select value={set.engine} disabled={gen} onChange={(e) => setS({ engine: e.target.value })}>
              <option value="server">Serveur local (Flask)</option><option value="local">Navigateur (WebGPU)</option>
            </select></div>}
          <MemoryPanel />
          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 16 }}>
            <button className="btn" onClick={exportJson}>Exporter (JSON)</button>
            <button className="btn btn-gold" onClick={() => setModal(null)}>Fermer</button>
          </div>
        </div>
      </div>

      {/* Raccourcis */}
      <div className={"ov" + (modal === "keys" ? " show" : "")} onClick={(e) => e.target === e.currentTarget && setModal(null)}>
        <div className="modal">
          <h3>⌨ Raccourcis</h3>
          {[["Nouvelle conversation", "Ctrl + N"], ["Rechercher", "Ctrl + K"], ["Cette aide", "Ctrl + /"], ["Envoyer", "Entrée"], ["Saut de ligne", "Maj + Entrée"], ["Arrêter la génération", "Échap"], ["Modifier le dernier message", "↑ (champ vide)"]].map(([a, b]) => (
            <div className="krow" key={a}><span>{a}</span><kbd>{b}</kbd></div>
          ))}
          <div style={{ textAlign: "right", marginTop: 14 }}><button className="btn btn-gold" onClick={() => setModal(null)}>Fermer</button></div>
        </div>
      </div>

      {/* Lightbox */}
      <div className={"ov lb" + (lb ? " show" : "")} onClick={() => setLb(null)}>{lb && <img src={lb} alt="Aperçu" />}</div>

      {/* Prénom */}
      <div className={"name-ov" + (!username ? " show" : "")} role="dialog" aria-modal="true" aria-labelledby="nameTitle">
        <div className="name-card">
          <svg className="owl" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">
            <path d="M50-4c11 0 18 7 18 16 0 6-3 10-7 14 2 1 4 4 4 7 0 5-4 8-8 8-2 0-4-1-5-2-1 1-3 2-5 2-4 0-8-3-8-8 0-3 2-6 4-7-4-4-7-8-7-14 0-9 7-16 14-16z" transform="translate(0 30)" fill="#d4af37" />
            <circle cx="42" cy="47" r="6" fill="#0b0704" /><circle cx="58" cy="47" r="6" fill="#0b0704" />
            <circle cx="42" cy="47" r="3" fill="#f0d383" /><circle cx="58" cy="47" r="3" fill="#f0d383" />
            <path d="M47 55h6l-3 6z" fill="#0b0704" />
          </svg>
          <h2 id="nameTitle">Umbrella✨</h2>
          <p>Comment dois-je vous appeler ?</p>
          <input ref={nameRef} type="text" value={nameDraft} maxLength={30} autoComplete="given-name" placeholder="Votre prénom…"
            onChange={(e) => setNameDraft(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); submitName(false); } }} />
          <button className="btn btn-gold" onClick={() => submitName(false)}>Continuer</button>
          <button className="name-skip" onClick={() => submitName(true)}>Passer cette étape</button>
        </div>
      </div>
    </>
  );
}

/* ════════════════════════════════════════════════════════════
   STYLES (Umbrella.html + utilitaires de src/styles/index.css)
   ════════════════════════════════════════════════════════════ */
const CSS = `
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0b0704;--bg-deep:#150e07;--surface:#16100a;--surface2:#221808;--surface3:#2b1f0c;
  --border:rgba(212,175,55,.14);--border-s:rgba(212,175,55,.4);
  --text:#f6ecd9;--muted:#8a7856;--sub:#cbb589;--accent:#d4af37;--accent2:#f0d383;
  --user-bub:linear-gradient(135deg,#332310,#2a1c0a);--danger:#c96a52;
  --fs:15.5px;--width:780px;
  --eo:cubic-bezier(.16,1,.3,1);--sp:cubic-bezier(.34,1.56,.64,1);
  --fd:'Iowan Old Style','Palatino Linotype',Georgia,serif;
  --ff:'Inter',-apple-system,'Segoe UI',sans-serif;
  --fm:'JetBrains Mono','Fira Code',monospace;
  --sh:0 10px 34px -10px rgba(0,0,0,.6);
}
html[data-theme=champagne]{--bg:#120d06;--surface:#1a130a;--accent:#e8c56a;--accent2:#fff0c2}
html[data-theme=emeraude]{--bg:#06110b;--bg-deep:#0a1d12;--surface:#0c1710;--surface2:#122317;--accent:#3fbf7f;--accent2:#a8ecd0;--border:rgba(63,191,127,.15);--border-s:rgba(63,191,127,.45);--user-bub:linear-gradient(135deg,#123524,#0e2a1b);--muted:#5e8a72;--sub:#a8d9bd;--text:#e9f6ee}
html[data-theme=saphir]{--bg:#060a14;--bg-deep:#0b1224;--surface:#0c111e;--surface2:#131a2e;--accent:#5b8def;--accent2:#a9c6ff;--border:rgba(91,141,239,.15);--border-s:rgba(91,141,239,.45);--user-bub:linear-gradient(135deg,#1a2947,#131f3a);--muted:#6b7a9c;--sub:#b9c8e8;--text:#e9eefb}
html[data-theme=ivoire]{--bg:#faf6ec;--bg-deep:#f1e9d6;--surface:#fffdf8;--surface2:#f3ecd9;--surface3:#ebdfc4;--border:rgba(150,110,30,.16);--border-s:rgba(150,110,30,.5);--text:#2b2110;--muted:#8a7856;--sub:#6b5836;--accent:#a8842c;--accent2:#7c5e14;--user-bub:linear-gradient(135deg,#f0e3c0,#e8d8ae);--danger:#b04a32;--sh:0 10px 34px -10px rgba(90,70,20,.25)}
html[data-theme=bordeaux]{--bg:#0f0507;--bg-deep:#1c0a10;--surface:#170a0c;--surface2:#221012;--surface3:#2b1418;--border:rgba(212,175,55,.14);--border-s:rgba(212,175,55,.45);--text:#f6ecd9;--muted:#8a7856;--sub:#cbb589;--accent:#d4af37;--accent2:#f0d383;--user-bub:linear-gradient(135deg,#3a1219,#2c0e14);--danger:#e0745a}
html,body{height:100%;height:100dvh;overflow:hidden}
body{background:radial-gradient(1200px 600px at 70% -10%,rgba(212,175,55,.07),transparent 60%),linear-gradient(180deg,var(--bg),var(--bg-deep));color:var(--text);font-family:var(--ff);font-size:var(--fs)}
html[data-anim=off] *{animation:none!important;transition:none!important}
::selection{background:rgba(212,175,55,.3)}
::-webkit-scrollbar{width:9px}::-webkit-scrollbar-thumb{background:var(--surface3);border-radius:8px;border:2px solid transparent;background-clip:content-box}::-webkit-scrollbar-thumb:hover{background:var(--border-s);background-clip:content-box}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:6px}
.app{display:flex;height:100dvh;position:relative}
.btn{border:1px solid var(--border);background:var(--surface2);color:var(--sub);border-radius:10px;padding:8px 12px;font-size:13px;cursor:pointer;font-family:var(--ff);transition:.2s var(--eo)}
.btn:hover{border-color:var(--border-s);color:var(--text)}
.btn-gold{background:linear-gradient(135deg,var(--accent),var(--accent2));color:#1a1204;font-weight:600;border:none}
/* ── Sidebar ── */
.side{width:284px;flex-shrink:0;background:var(--surface);border-right:1px solid var(--border);display:flex;flex-direction:column;z-index:60}
.side-top{padding:16px 14px 8px}
.brand{display:flex;align-items:center;gap:10px;font-family:var(--fd);font-size:18px;font-weight:600;letter-spacing:.5px;margin-bottom:14px}

.new-chat{width:100%;display:flex;align-items:center;justify-content:center;gap:8px;padding:11px;border-radius:12px;font-size:14px}
.search{margin:10px 14px;display:flex;align-items:center;gap:8px;background:var(--bg-deep);border:1px solid var(--border);border-radius:10px;padding:8px 11px}
.search input{flex:1;background:none;border:none;outline:none;color:var(--text);font-family:var(--ff);font-size:13px}
.search input::placeholder{color:var(--muted)}
.clist{flex:1;overflow-y:auto;padding:2px 10px 8px}
.citem{display:flex;align-items:center;gap:8px;padding:9px 10px;border-radius:10px;cursor:pointer;color:var(--sub);font-size:13.5px;transition:.15s;position:relative}
.citem:hover{background:var(--surface2);color:var(--text)}
.citem.on{background:var(--surface2);color:var(--text)}
.citem.on::before{content:'';position:absolute;left:0;top:20%;bottom:20%;width:3px;border-radius:3px;background:linear-gradient(var(--accent),var(--accent2))}
.citem .t{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.citem .x{opacity:0;font-size:12px;color:var(--muted);padding:2px;border-radius:4px;flex-shrink:0}
.citem:hover .x{opacity:1}.citem .x:hover{color:var(--danger)}
.side-foot{padding:12px 14px;border-top:1px solid var(--border);display:flex;gap:8px}
.side-foot .btn{flex:1;font-size:12.5px}
/* ── Header ── */
.main{flex:1;display:flex;flex-direction:column;min-width:0;position:relative}
.head{display:flex;align-items:center;gap:10px;padding:10px 16px;border-bottom:1px solid var(--border);backdrop-filter:blur(10px);background:color-mix(in srgb,var(--bg) 75%,transparent);z-index:20}
.hamb{display:none}
.model-pill{display:flex;align-items:center;gap:7px;background:var(--surface2);border:1px solid var(--border);border-radius:999px;padding:7px 14px;font-size:13px;color:var(--accent2);cursor:pointer;font-family:var(--fd);transition:.2s;user-select:none}
.model-pill:hover{border-color:var(--border-s)}
.model-pill .dot{width:7px;height:7px;border-radius:50%;background:var(--accent);box-shadow:0 0 7px var(--accent);animation:pul 2.2s infinite}
@keyframes pul{0%,100%{opacity:1}50%{opacity:.45}}
.icon-b{width:35px;height:35px;border-radius:10px;display:flex;align-items:center;justify-content:center;border:1px solid var(--border);background:var(--surface);color:var(--sub);cursor:pointer;font-size:15px;transition:.25s var(--sp)}
.icon-b:hover{border-color:var(--border-s);color:var(--text);transform:translateY(-1px)}
.icon-b:active{transform:scale(.9)}
/* Chat */
.chat{flex:1;overflow-y:auto;scroll-behavior:smooth}
.thread{max-width:var(--width);margin:0 auto;padding:28px 20px 30px;display:flex;flex-direction:column;gap:22px}
.m-user{display:flex;justify-content:flex-end;animation:up .4s var(--eo)}
.m-user .bb{max-width:78%;background:var(--user-bub);border:1px solid var(--border);border-radius:18px 18px 5px 18px;padding:12px 16px;line-height:1.6;white-space:pre-wrap;word-break:break-word}
.m-bot{display:flex;gap:14px;animation:up .4s var(--eo)}
.av{width:34px;height:34px;border-radius:10px;flex-shrink:0;background:linear-gradient(135deg,var(--accent),var(--accent2));display:flex;align-items:center;justify-content:center;color:#1a1204;font-size:16px;font-weight:700;box-shadow:0 0 16px rgba(212,175,55,.25);margin-top:2px}
.m-bot .col{flex:1;min-width:0}
.m-bot .who{font-family:var(--fd);font-size:13px;color:var(--accent2);margin-bottom:7px;letter-spacing:.4px;display:flex;align-items:center;gap:7px}
.m-bot .who .badge{font-size:10.5px;background:var(--surface2);border:1px solid var(--border);border-radius:5px;padding:1px 6px;color:var(--muted);font-family:var(--ff)}
@keyframes up{from{opacity:0;transform:translateY(12px)}}
/* Bloc reflexion */
.think{border:1px solid var(--border);border-radius:13px;margin-bottom:12px;overflow:hidden;background:color-mix(in srgb,var(--surface) 60%,transparent)}
.think>.tk{display:flex;align-items:center;gap:8px;padding:9px 13px;cursor:pointer;font-size:12.5px;color:var(--muted);user-select:none;transition:.2s}
.think>.tk:hover{color:var(--sub)}
.think>.tk .arr{transition:transform .25s var(--eo);font-size:10px}
.think.open>.tk .arr{transform:rotate(90deg)}
.think>.tc{display:none;padding:0 14px 12px;font-size:13px;line-height:1.6;color:var(--muted);border-left:2px solid var(--border);margin:0 14px;font-style:italic}
.think.open>.tc{display:block}
/* Corps rendu */
.body{line-height:1.72;word-break:break-word}
.body>:first-child{margin-top:0}.body>:last-child{margin-bottom:0}
.body p{margin:.55em 0}
.body h1,.body h2,.body h3,.body h4{font-family:var(--fd);color:var(--accent2);margin:.9em 0 .4em;line-height:1.3}
.body h1{font-size:1.4em}.body h2{font-size:1.22em}.body h3{font-size:1.08em}.body h4{font-size:1em}
.body ul,.body ol{margin:.5em 0;padding-left:1.5em}
.body li{margin:.22em 0}
.body a{color:var(--accent);text-decoration:none;border-bottom:1px solid var(--border-s)}
.body a:hover{color:var(--accent2)}
.body strong{color:var(--accent2)}
.body blockquote{border-left:3px solid var(--accent);background:rgba(212,175,55,.06);padding:8px 14px;margin:.6em 0;border-radius:0 10px 10px 0;color:var(--sub)}
.body hr{border:none;border-top:1px solid var(--border);margin:1.1em 0}
.body code{font-family:var(--fm);font-size:.86em;background:rgba(212,175,55,.11);padding:2.5px 6px;border-radius:6px;color:var(--accent2)}
.body pre{margin:.7em 0;border-radius:13px;border:1px solid var(--border);overflow:hidden;position:relative;background:#0d0906}
.body pre code{display:block;padding:14px 15px;overflow-x:auto;background:none;border:none;font-size:.85em;line-height:1.6;color:#e8dcc0}
.copier{position:absolute;top:8px;right:8px;font-size:11px;padding:4px 10px;border-radius:7px;border:1px solid var(--border);background:var(--surface2);color:var(--sub);cursor:pointer;opacity:.7;transition:.2s;z-index:2;font-family:var(--ff)}
.runbox{margin:10px 0}.body .runbox>pre{margin:0;border-radius:13px 13px 0 0}.body .run-out pre.run-body{border:none;border-radius:0;margin:0}
.runner{position:absolute;top:8px;right:72px;font-size:11px;padding:4px 10px;border-radius:7px;border:1px solid var(--border-s);background:rgba(212,175,55,.12);color:var(--accent);cursor:pointer;z-index:2;font-family:var(--ff)}
.runner:disabled{opacity:.5;cursor:wait}
.run-out{border:1px solid var(--border);border-top:none;border-radius:0 0 10px 10px;background:var(--surface2);padding:8px 12px;font-size:12.5px}
.run-out.bad{border-color:rgba(220,80,80,.5)}
.run-head{color:var(--sub);font-size:11.5px;margin-bottom:4px}.run-out.bad .run-head{color:#e07070}
.run-body{margin:0!important;white-space:pre-wrap;word-break:break-word;max-height:220px;overflow:auto;background:transparent!important;padding:0!important}
.fixer{margin-top:8px;font-size:12px;padding:5px 12px;border-radius:8px;border:1px solid var(--border-s);background:transparent;color:var(--accent);cursor:pointer;font-family:var(--ff)}
.copier:hover{opacity:1;color:var(--accent);border-color:var(--border-s)}
.body table{border-collapse:collapse;margin:.7em 0;font-size:.9em;display:block;overflow-x:auto}
.body th,.body td{border:1px solid var(--border);padding:7px 12px;text-align:left}
.body th{background:var(--surface2);color:var(--accent2);font-family:var(--fd)}
.katex{font-size:1.06em}
/* Barre actions assistant */
.tools{display:flex;align-items:center;gap:2px;margin-top:10px;opacity:0;transition:opacity .2s}
.m-bot:hover .tools{opacity:1}
.tools.on{opacity:1}
.tool{width:30px;height:30px;display:flex;align-items:center;justify-content:center;border-radius:8px;color:var(--muted);cursor:pointer;font-size:14px;transition:.15s;background:none}
.tool:hover{background:var(--surface2);color:var(--accent)}
.tool.on{color:var(--accent)}
.tool.off{color:var(--danger)}
.tools .sep{width:1px;height:18px;background:var(--border);margin:0 4px}
/* Typing */
.typer{display:inline-flex;gap:6px;padding:4px 0}
.typer span{width:8px;height:8px;border-radius:50%;background:var(--accent);animation:bj 1.3s infinite}
.typer span:nth-child(2){animation-delay:.18s}.typer span:nth-child(3){animation-delay:.36s}
@keyframes bj{0%,60%,100%{transform:none;opacity:.35}30%{transform:translateY(-7px);opacity:1}}
.cur{display:inline-block;width:9px;height:1.05em;background:var(--accent);vertical-align:text-bottom;margin-left:2px;border-radius:2px;animation:bl .9s steps(1) infinite}
@keyframes bl{50%{opacity:0}}
/* Piece jointe */
.attach{display:inline-flex;align-items:center;gap:8px;background:var(--surface2);border:1px solid var(--border);border-radius:11px;padding:7px 12px;font-size:12.5px;color:var(--sub);max-width:100%}
.attach .sz{color:var(--muted);font-size:11px}
/* Accueil */
.home {
    max-width: 680px;
    width: 100%;
    margin: auto;
    padding: 24px;
    text-align: center;

    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;

    min-height: 60vh;

    animation: up .5s var(--eo);
}
/* Cerveau Umbrella */

.think-brain {
  flex-shrink: 0;
  color: var(--accent2);
  transition: opacity .2s;
}

.think-brain.is-thinking {
  animation: brainPulse 1.2s ease-in-out infinite;
  filter: drop-shadow(0 0 5px var(--accent2));
}

@keyframes brainPulse {
  0%, 100% {
    opacity: .35;
    transform: scale(.92);
  }

  50% {
    opacity: 1;
    transform: scale(1.08);
  }
}

.think-action {
  margin-left: auto;
  font-size: 10px;
  opacity: .55;
}

.think > .tk {
  width: 100%;
  border: 0;
  background: transparent;
  font-family: inherit;
  text-align: left;
  cursor: pointer;
}

@media (prefers-reduced-motion: reduce) {
  .think-brain.is-thinking {
    animation: none;
    opacity: 1;
    filter: none;
  }
}
@keyframes goldp{0%,100%{box-shadow:0 0 40px rgba(212,175,55,.3)}50%{box-shadow:0 0 60px rgba(212,175,55,.55)}}
.home h1{font-family:var(--fd);font-size:31px;font-weight:600;letter-spacing:.3px;background:linear-gradient(120deg,var(--accent),var(--accent2),var(--accent));background-size:220%;-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;animation:flow 5.5s linear infinite}
@keyframes flow{to{background-position:220%}}
.home .sub{color:var(--muted);margin:11px 0 30px;font-size:14.5px;line-height:1.6}
.chips{display:flex;flex-wrap:wrap;gap:10px;justify-content:center}
.chip{display:flex;align-items:center;gap:9px;background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:11px 16px;cursor:pointer;font-size:13.5px;color:var(--sub);transition:.25s var(--eo)}
.chip:hover{border-color:var(--border-s);color:var(--text);transform:translateY(-2px);background:var(--surface2)}
.chip .ic{color:var(--accent);font-size:15px}
/* Composer */
.comp-wrap{flex-shrink:0;padding:6px 18px calc(14px + env(safe-area-inset-bottom));background:linear-gradient(to top,var(--bg) 70%,transparent);position:relative}
.comp{max-width:var(--width);margin:0 auto;background:var(--surface);border:1px solid var(--border);border-radius:22px;padding:10px 12px 8px;transition:border-color .3s;box-shadow:var(--sh)}
.comp:focus-within{border-color:var(--border-s)}
.comp .att-bar{display:none;gap:8px;flex-wrap:wrap;padding:0 4px 8px}
.comp .att-bar.show{display:flex}
.att-chip{display:inline-flex;align-items:center;gap:7px;background:var(--surface2);border:1px solid var(--border);border-radius:9px;padding:5px 10px;font-size:12px;color:var(--sub)}
.att-chip .rm{cursor:pointer;color:var(--muted)}.att-chip .rm:hover{color:var(--danger)}
.comp-row{display:flex;align-items:flex-end;gap:8px}
.comp-row textarea{flex:1;background:none;border:none;outline:none;resize:none;color:var(--text);font-family:var(--ff);font-size:var(--fs);line-height:1.55;max-height:190px;padding:7px 4px}
.comp-row textarea::placeholder{color:var(--muted)}
.cbtn{width:36px;height:36px;border-radius:11px;border:1px solid var(--border);background:var(--surface2);color:var(--sub);cursor:pointer;display:flex;align-items:center;justify-content:center;font-size:15px;transition:.25s var(--sp);flex-shrink:0}
.cbtn:hover{border-color:var(--border-s);color:var(--text)}
.cbtn:active{transform:scale(.88)}
.cbtn.rec{color:#e05a4e;animation:pul 1.2s infinite}
.cbtn.web-on{color:var(--accent);border-color:var(--border-s);background:rgba(212,175,55,.12)}
.cbtn.think-on{color:var(--accent);border-color:var(--border-s);background:rgba(212,175,55,.12)}
.srcs{margin-top:8px;font-size:11.5px;color:var(--muted)}
.srcs a{color:var(--accent);text-decoration:none}
.srcs a:hover{text-decoration:underline}
.offline-tag{margin-top:8px;font-size:11.5px;color:var(--muted);border-top:1px dashed var(--border);padding-top:6px}
.send{width:38px;height:38px;border-radius:12px;border:none;background:linear-gradient(135deg,var(--accent),var(--accent2));color:#1a1204;font-size:15px;cursor:pointer;display:flex;align-items:center;justify-content:center;transition:.25s var(--sp);flex-shrink:0}
.send:hover{transform:scale(1.08)}.send:active{transform:scale(.9)}
.send:disabled{opacity:.3;cursor:not-allowed;transform:none}
.send.stop{background:var(--danger);color:#fff}
.comp-foot {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    max-width: var(--width);
    margin: 7px auto 0;
    padding: 0 8px;
    font-size: 11.5px;
    color: var(--muted);
}

.comp-foot > span:last-child {
    position: absolute;
    right: 8px;
}
.model-tag{display:flex;align-items:center;gap:5px}
.jump-b{position:absolute;right:26px;bottom:120px;width:38px;height:38px;border-radius:50%;background:var(--surface2);border:1px solid var(--border-s);color:var(--accent);cursor:pointer;display:flex;align-items:center;justify-content:center;font-size:16px;opacity:0;pointer-events:none;transition:.3s var(--eo);z-index:20;box-shadow:var(--sh)}
.jump-b.show{opacity:1;pointer-events:auto}
/* Menu modele */
.mitem{display:flex;align-items:center;gap:10px;padding:9px 11px;border-radius:9px;cursor:pointer;font-size:13px;color:var(--sub);transition:.15s}
.mitem:hover{background:var(--surface2);color:var(--text)}
.mitem .ck{margin-left:auto;color:var(--accent);opacity:0;font-size:12px}
.mitem.on .ck{opacity:1}
.mitem .md{font-size:11px;color:var(--muted)}
/* Toast + modal */
.toast{position:fixed;bottom:100px;left:50%;transform:translateX(-50%) translateY(16px);background:var(--surface2);border:1px solid var(--border-s);color:var(--accent2);padding:10px 20px;border-radius:12px;font-size:13px;opacity:0;pointer-events:none;transition:.35s var(--eo);z-index:999;box-shadow:var(--sh)}
.toast.show{opacity:1;transform:translateX(-50%)}
.ov{position:fixed;inset:0;background:rgba(0,0,0,.55);backdrop-filter:blur(4px);display:none;align-items:center;justify-content:center;z-index:100}
.ov.show{display:flex;animation:fi .25s}
@keyframes fi{from{opacity:0}}
.modal{background:var(--surface);border:1px solid var(--border-s);border-radius:18px;padding:22px;max-width:470px;width:92%;max-height:82vh;overflow-y:auto;box-shadow:var(--sh);animation:up .3s var(--eo)}
.modal h3{font-family:var(--fd);color:var(--accent2);margin-bottom:14px;font-size:17px}
.orow{display:flex;align-items:center;justify-content:space-between;padding:9px 2px;font-size:13.5px;color:var(--sub);gap:10px}
.orow select,.orow input[type=range]{background:var(--bg-deep);border:1px solid var(--border);color:var(--text);border-radius:8px;padding:6px 10px;font-family:var(--ff);font-size:13px}
.orow select option{background:var(--surface)}
.sws{display:flex;gap:9px}
.sw{width:26px;height:26px;border-radius:50%;cursor:pointer;border:2px solid transparent;transition:.2s}
.sw.on{border-color:var(--text);transform:scale(1.18)}
.krow{display:flex;justify-content:space-between;padding:7px 2px;font-size:13px;color:var(--sub)}
.krow kbd{background:var(--surface2);border:1px solid var(--border);border-radius:6px;padding:2px 8px;font-family:var(--fm);font-size:11.5px;color:var(--accent2)}
/* Responsive */
.scrim{display:none}
@media(max-width:840px){
 .side{position:fixed;top:0;bottom:0;left:0;transform:translateX(-100%);transition:transform .35s var(--eo);width:290px}
 .side.open{transform:none;box-shadow:var(--sh)}
 .hamb{display:flex}
 .scrim{display:block;position:fixed;inset:0;background:rgba(0,0,0,.5);opacity:0;pointer-events:none;transition:opacity .3s;z-index:55}
 .scrim.show{opacity:1;pointer-events:auto}
 .m-user .bb{max-width:90%}
 .home{padding-top:6vh}.home h1{font-size:25px}
 .thread{padding:20px 14px 30px}
 .m-menu-mobile{display:none}
}
.Umbrella-label{font-weight:700;letter-spacing:.2px;font-size:15px}
/* ── Accueil / prénom (remplace le prompt() bloquant) ── */
.name-ov{position:fixed;inset:0;background:rgba(0,0,0,.68);backdrop-filter:blur(4px);display:flex;align-items:center;justify-content:center;padding:20px;opacity:0;pointer-events:none;transition:opacity .3s var(--eo);z-index:200}
.name-ov.show{opacity:1;pointer-events:auto;display:flex}
.name-card{width:100%;max-width:360px;background:var(--surface);border:1px solid var(--border-s);border-radius:18px;box-shadow:var(--sh);padding:28px 26px;text-align:center;transform:translateY(10px) scale(.97);opacity:0;transition:transform .38s var(--sp),opacity .3s var(--eo)}
.name-ov.show .name-card{transform:translateY(0) scale(1);opacity:1}
.name-card .owl{width:46px;height:46px;margin:0 auto 14px}
.name-card h2{font-family:var(--fd);font-size:19px;font-weight:600;margin-bottom:8px;color:var(--accent2)}
.name-card p{color:var(--muted);font-size:13.5px;margin-bottom:16px;line-height:1.5}

.name-card input{width:100%;background:var(--bg-deep);border:1px solid var(--border);border-radius:11px;padding:11px 14px;color:var(--text);font-family:var(--ff);font-size:14.5px;outline:none;margin-bottom:12px;text-align:center;transition:border-color .2s}
.name-card input:focus{border-color:var(--border-s)}
.name-card .btn-gold{width:100%;padding:11px;border-radius:11px;font-size:14px;margin-bottom:8px}
.name-card .name-skip{background:none;border:none;color:var(--muted);font-size:12.5px;cursor:pointer;text-decoration:underline;text-underline-offset:2px}
.name-card .name-skip:hover{color:var(--sub)}
/* ── v8 : améliorations ── */
.m-user{flex-direction:column;align-items:flex-end}
.uact{display:flex;gap:2px;margin-top:4px;opacity:0;transition:opacity .2s}
.m-user:hover .uact,.uact:focus-within{opacity:1}
.uact .tool{width:26px;height:26px;font-size:13px}
.uimgs{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px;justify-content:flex-end}
.uimgs img{max-width:200px;max-height:160px;border-radius:10px;border:1px solid var(--border);cursor:zoom-in;object-fit:cover}
.att-chip img{width:22px;height:22px;object-fit:cover;border-radius:5px}
.grp{font-size:11px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted);padding:14px 10px 4px}
.citem.pinned .t::before{content:'📌 ';font-size:10.5px}
.lang{position:absolute;top:9px;left:14px;font-size:11px;color:var(--muted);font-family:var(--fm);z-index:1;text-transform:lowercase}
.body pre.has-lang code{padding-top:34px}
.comp.drop-on{border-color:var(--accent);box-shadow:0 0 0 3px rgba(212,175,55,.18)}
.ov.lb{cursor:zoom-out}
.ov.lb img{max-width:92vw;max-height:88vh;border-radius:12px;box-shadow:var(--sh)}

/* ── src/styles/index.css : utilitaires ── */
.scrollbar-thin{scrollbar-width:thin;scrollbar-color:color-mix(in oklab,CanvasText 28%,transparent) transparent}
.scrollbar-thin::-webkit-scrollbar{width:5px;height:5px}
.scrollbar-thin::-webkit-scrollbar-track{background:transparent}
.scrollbar-thin::-webkit-scrollbar-thumb{background:color-mix(in oklab,CanvasText 22%,transparent);border-radius:9999px}
.glass{background:color-mix(in oklab,var(--surface) 72%,transparent);border:1px solid var(--border);box-shadow:var(--sh);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px)}
.text-balance{text-wrap:balance}
/* ── moteur local WebGPU (App.jsx / Progress.jsx) ── */
.spark{color:var(--accent);margin-right:6px}
.mut{color:var(--muted);font-size:12.5px}
.err{color:var(--danger);font-size:13px;margin:8px 0}
.engine{max-width:460px;margin:22px auto 0;padding:20px 22px;border-radius:16px;text-align:center;display:flex;flex-direction:column;align-items:center;gap:10px}
.engine p{font-size:13.5px;color:var(--sub)}
.spin{width:30px;height:30px;border-radius:50%;border:3px solid var(--border);border-top-color:var(--accent);animation:Umbrella-spin .8s linear infinite}
@keyframes Umbrella-spin{to{transform:rotate(360deg)}}
.prog{width:100%;border-radius:99px;background:var(--surface3);overflow:hidden;text-align:left}
.prog-bar{background:linear-gradient(90deg,var(--accent),var(--accent2));color:#1a1204;font-size:12px;font-weight:600;padding:4px 10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;transition:width .2s;min-width:90px}
`;
