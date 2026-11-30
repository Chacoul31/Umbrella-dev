/**
 * telegram.js — Pont Telegram ⇄ Umbrella (le modèle tourne dans l'onglet Umbrella, en WebGPU).
 *
 *   Telegram ──► telegram.js ──WebSocket local──► page Umbrella (modèle chargé) ──► réponse en streaming
 *
 * Installation :   npm i ws
 * Lancement    :   node telegram.js          (laissez aussi « npm run dev » et l'onglet Umbrella ouverts, modèle chargé)
 *
 * .env (à côté de ce fichier) :
 *   TELEGRAM_BOT_TOKEN=123456:ABC...        jeton donné par @BotFather
 *   ALLOWED_IDS=12345678                    identifiants Telegram autorisés, séparés par des virgules
 *   Umbrella_WS_PORT=5174                      (défaut 5174)
 *   Umbrella_ORIGINS=http://localhost:5173,http://127.0.0.1:5173   origines autorisées pour le WebSocket
 *
 * Sécurité : sans ALLOWED_IDS le bot refuse tout le monde et affiche l'identifiant de l'expéditeur
 * dans la console et dans le chat, pour que vous puissiez le recopier dans .env.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { WebSocketServer } from 'ws';

const DIR = path.dirname(fileURLToPath(import.meta.url));

function loadEnv() {
    for (const file of [path.join(process.cwd(), '.env'), path.join(DIR, '.env')]) {
        if (!fs.existsSync(file)) continue;
        for (const raw of fs.readFileSync(file, 'utf8').split(/\r?\n/)) {
            const line = raw.trim();
            if (!line || line.startsWith('#')) continue;
            const i = line.indexOf('=');
            if (i < 1) continue;
            const key = line.slice(0, i).trim();
            let value = line.slice(i + 1).trim();
            if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) value = value.slice(1, -1);
            if (process.env[key] === undefined) process.env[key] = value;
        }
    }
}
loadEnv();

const TOKEN = process.env.TELEGRAM_BOT_TOKEN || process.env.TELEGRAM_TOKEN;
const PORT = Number(process.env.Umbrella_WS_PORT || 5174);
const API = (process.env.TELEGRAM_API || 'https://api.telegram.org') + '/bot' + (TOKEN || '');
const ALLOWED = new Set((process.env.ALLOWED_IDS || '').split(',').map((x) => x.trim()).filter(Boolean));
const ORIGINS = new Set((process.env.Umbrella_ORIGINS || 'http://localhost:5173,http://127.0.0.1:5173').split(',').map((x) => x.trim()).filter(Boolean));

if (!TOKEN) {
    console.error('TELEGRAM_BOT_TOKEN absent dans .env');
    process.exit(1);
}

const EDIT_INTERVAL = 1000;   // Telegram limite les modifications d'un même message
const MAX_LENGTH = 3800;      // < 4096 (limite Telegram) : marge pour les balises HTML
const THINK_SHOW = 1400;      // caractères de réflexion visibles (fin du texte)
const JOB_TIMEOUT = 600000;

const wss = new WebSocketServer({
    host: '127.0.0.1',
    port: PORT,
    // Seule la page Umbrella locale peut se connecter (une autre page web ne peut pas détourner le pont)
    verifyClient: ({ origin }) => ORIGINS.has(origin || ''),
});

let Umbrella = null;
let offset = 0;
let activeJob = null;
let stopping = false;

const queue = [];
const pending = new Map();
const busy = new Set();
const histories = new Map();
const hideThink = new Set();

const log = (m) => console.log('[' + new Date().toLocaleTimeString() + '] [Umbrella] ' + m);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/* ───────────── Telegram ───────────── */
async function telegram(method, payload = {}) {
    const response = await fetch(API + '/' + method, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(60000),
    });
    const result = await response.json();
    if (!response.ok || !result.ok) {
        const error = new Error(result.description || 'Erreur Telegram');
        error.retryAfter = result.parameters?.retry_after;
        throw error;
    }
    return result.result;
}

function chunks(text, n = MAX_LENGTH) {
    const out = [];
    let t = String(text || '');
    while (t.length > n) {
        let i = t.lastIndexOf('\n', n);
        if (i < n * 0.5) i = t.lastIndexOf(' ', n);
        if (i < n * 0.5) i = n;
        out.push(t.slice(0, i));
        t = t.slice(i).replace(/^\s+/, '');
    }
    if (t) out.push(t);
    return out;
}

const sendMessage = async (chatId, text, html = false) => {
    let result = null;
    for (const part of chunks(text)) {
        if (!part.trim()) continue;
        result = await telegram('sendMessage', { chat_id: chatId, text: part, disable_web_page_preview: true, ...(html ? { parse_mode: 'HTML' } : {}) });
    }
    return result;
};

/* ───────────── Affichage : réflexion repliable + réponse ───────────── */
function render(job, final = false) {
    const think = job.thinkingText.trim();
    const answer = job.answerText;
    let html = '';
    if (think && !hideThink.has(job.chatId)) {
        const shown = think.length > THINK_SHOW ? '…' + think.slice(-THINK_SHOW) : think;
        html += `<blockquote expandable>🧠 ${answer || final ? 'Réflexion' : 'Réflexion en cours…'}\n${esc(shown)}</blockquote>\n`;
    }
    const room = MAX_LENGTH - html.length - 20;
    const a = answer.length > room ? (final ? answer.slice(0, room) : '…' + answer.slice(-room)) : answer;
    html += esc(a);
    if (!final && a) html += ' ▍';
    return html.trim() || '🧠 Umbrella réfléchit…';
}

async function editStream(job, final = false) {
    if (!job.messageId || job.editing) return;
    if (!final && !job.dirty) return;
    job.dirty = false;
    job.editing = true;
    try {
        await telegram('editMessageText', { chat_id: job.chatId, message_id: job.messageId, text: render(job, final), parse_mode: 'HTML', disable_web_page_preview: true });
    } catch (error) {
        if (error.retryAfter) job.lastEdit = Date.now() + error.retryAfter * 1000;
        if (!/message is not modified/i.test(error.message)) log('Streaming : ' + error.message);
    } finally {
        job.editing = false;
        job.lastEdit = Math.max(job.lastEdit || 0, Date.now());
        if (job.dirty && !job.editTimer && !final) {
            job.editTimer = setTimeout(() => { job.editTimer = null; editStream(job); }, EDIT_INTERVAL);
        }
    }
}

function scheduleEdit(job) {
    job.dirty = true;
    if (job.editTimer || job.editing) return;
    const wait = Math.max(0, EDIT_INTERVAL - (Date.now() - (job.lastEdit || 0)));
    job.editTimer = setTimeout(() => { job.editTimer = null; editStream(job); }, wait);
}

async function flushStream(job) {
    clearTimeout(job.editTimer);
    job.editTimer = null;
    while (job.editing) await sleep(40);
    await editStream(job, true);
}

/* ───────────── Jobs ───────────── */
function finishJob(id) {
    const job = pending.get(id);
    if (!job) return null;
    clearTimeout(job.timer);
    clearTimeout(job.editTimer);
    pending.delete(id);
    busy.delete(job.chatId);
    if (activeJob === id) activeJob = null;
    return job;
}

const UmbrellaUp = () => Umbrella && Umbrella.readyState === 1;
function sendToUmbrella(data) {
    if (!UmbrellaUp()) return false;
    try { Umbrella.send(JSON.stringify(data)); return true; } catch (e) { log(e.message); return false; }
}

async function dispatchNext() {
    if (!UmbrellaUp() || activeJob || !queue.length) return;
    const job = queue.shift();
    activeJob = job.id;
    Object.assign(job, { thinkingText: '', answerText: '', messageId: null, lastEdit: 0, editTimer: null, editing: false, dirty: false });
    try {
        const placeholder = await telegram('sendMessage', { chat_id: job.chatId, text: '🧠 Umbrella réfléchit…' });
        job.messageId = placeholder?.message_id || null;
    } catch (e) { log(e.message); }
    job.timer = setTimeout(async () => {
        const expired = finishJob(job.id);
        if (expired) await sendMessage(expired.chatId, "Umbrella ne répond pas. Vérifiez que le modèle est chargé.").catch(() => {});
        dispatchNext();
    }, JOB_TIMEOUT);
    pending.set(job.id, job);
    if (!sendToUmbrella({ type: 'Umbrella:generate', id: job.id, chatId: job.chatId, text: job.text, userName: job.userName, history: histories.get(job.chatId) || [] })) {
        finishJob(job.id);
        busy.add(job.chatId);
        queue.unshift(job);
    }
}

/* ───────────── Commandes ───────────── */
async function command(chatId, text, name) {
    const cmd = (/^\/(\w+)(?:@\w+)?/.exec(text) || [])[1];
    if (!cmd) return false;
    const c = cmd.toLowerCase();
    if (c === 'start' || c === 'help') {
        await sendMessage(chatId, `Bonjour ${name} ! Je suis Umbrella.\n\n/new — nouvelle conversation\n/stop — arrêter la génération\n/think — afficher / masquer la réflexion\n/help — aide`);
    } else if (c === 'new' || c === 'reset') {
        histories.delete(chatId);
        await sendMessage(chatId, 'Nouvelle conversation.');
    } else if (c === 'think') {
        if (hideThink.has(chatId)) { hideThink.delete(chatId); await sendMessage(chatId, '🧠 Réflexion affichée.'); }
        else { hideThink.add(chatId); await sendMessage(chatId, 'Réflexion masquée.'); }
    } else if (c === 'stop') {
        const active = [...pending.entries()].find(([, j]) => j.chatId === chatId);
        const queued = queue.findIndex((j) => j.chatId === chatId);
        if (active) { sendToUmbrella({ type: 'Umbrella:stop', id: active[0], chatId }); await sendMessage(chatId, 'Arrêt demandé.'); }
        else if (queued >= 0) { queue.splice(queued, 1); busy.delete(chatId); await sendMessage(chatId, 'Retiré de la file.'); }
        else await sendMessage(chatId, 'Aucune génération en cours.');
    } else await sendMessage(chatId, 'Commande inconnue. Utilisez /help.');
    return true;
}

async function handleMessage(message) {
    if (!message?.chat || typeof message.text !== 'string') return;
    const chatId = message.chat.id;
    const user = message.from || {};
    const uid = String(user.id || '');
    if (!ALLOWED.has(uid)) {
        log('Utilisateur refusé : ' + uid + (user.username ? ' (@' + user.username + ')' : '') + ' → ajoutez-le à ALLOWED_IDS pour l\'autoriser.');
        await sendMessage(chatId, 'Accès non autorisé.\nVotre identifiant : ' + uid);
        return;
    }
    const text = message.text.trim();
    if (!text) return;
    const name = [user.first_name, user.last_name].filter(Boolean).join(' ') || user.username || 'Utilisateur';
    if (await command(chatId, text, name)) return;
    if (busy.has(chatId)) { await sendMessage(chatId, "Attendez la fin de la réponse précédente (ou /stop)."); return; }
    if (!UmbrellaUp()) { await sendMessage(chatId, "Umbrella est déconnecté. Contacter Sanogo afin qu'il charge le modèle dans son environnement de test."); return; }
    busy.add(chatId);
    queue.push({ id: crypto.randomUUID(), chatId, text, userName: name });
    dispatchNext();
}

/* ───────────── Messages venant d'Umbrella ───────────── */
async function handleUmbrella(raw) {
    let data;
    try { data = JSON.parse(raw.toString()); } catch { return; }

    if (data.type === 'Umbrella:ready') { log('Umbrella prêt (modèle chargé).'); dispatchNext(); return; }

    if (data.type === 'Umbrella:stream' && data.id) {
        const job = pending.get(data.id);
        if (!job) return;
        const token = String(data.token || '');
        if (data.phase === 'thinking') job.thinkingText += token;
        else if (data.phase === 'answer') job.answerText += token;
        scheduleEdit(job);
        return;
    }

    if (data.type === 'Umbrella:reply' && data.id) {
        const job = finishJob(data.id);
        if (!job) return;
        const answer = String(data.text || '').trim() || '(Réponse vide)';
        // la réflexion finale (si le flux n'en a pas transmis) et la réponse complète remplacent le texte du flux
        if (data.thinking && !job.thinkingText.trim()) job.thinkingText = String(data.thinking);
        job.answerText = answer;
        const history = histories.get(job.chatId) || [];
        history.push({ role: 'user', content: job.text }, { role: 'assistant', content: answer.split('\n\nSources :')[0] });
        histories.set(job.chatId, history.slice(-12));
        try {
            // 1er morceau dans le message streamé, le reste en messages suivants
            const room = MAX_LENGTH - (job.thinkingText.trim() && !hideThink.has(job.chatId) ? Math.min(job.thinkingText.trim().length, THINK_SHOW) + 60 : 0) - 20;
            const parts = chunks(answer, Math.max(800, room));
            job.answerText = parts[0];
            if (job.messageId) await flushStream(job);
            else await sendMessage(job.chatId, parts[0]);
            for (const p of parts.slice(1)) await sendMessage(job.chatId, p);
        } catch (e) {
            log(e.message);
            await sendMessage(job.chatId, answer).catch(() => {});
        }
        dispatchNext();
        return;
    }

    if (data.type === 'Umbrella:error' && data.id) {
        const job = finishJob(data.id);
        if (!job) return;
        const message = 'Erreur Umbrella : ' + (data.message || 'inconnue');
        await sendMessage(job.chatId, message).catch(() => {});
        dispatchNext();
    }
}

/* ───────────── Connexion Umbrella (une seule page à la fois) ───────────── */
wss.on('connection', (socket) => {
    if (UmbrellaUp()) { // une page Umbrella est déjà connectée : on refuse la seconde (évite la guerre de reconnexions)
        log('Seconde page Umbrella refusée (une est déjà connectée).');
        socket.close(1013, 'déjà connecté');
        return;
    }
    log('Interface Umbrella connectée.');
    Umbrella = socket;
    socket.alive = true;
    socket.on('pong', () => { socket.alive = true; });
    socket.send(JSON.stringify({ type: 'Umbrella:bridge-ready' }));
    socket.on('message', (raw) => handleUmbrella(raw).catch((e) => log(e.message)));
    socket.on('close', async () => {
        if (Umbrella !== socket) return;
        Umbrella = null;
        log('Umbrella déconnecté.');
        for (const [id] of [...pending]) {
            const job = finishJob(id);
            if (job) await sendMessage(job.chatId, "Umbrella s'est déconnecté pendant la réponse.").catch(() => {});
        }
    });
    socket.on('error', (e) => log(e.message));
});

// détecte une page figée / fermée sans fermeture propre
setInterval(() => {
    if (!Umbrella) return;
    if (Umbrella.alive === false) { try { Umbrella.terminate(); } catch {} return; }
    Umbrella.alive = false;
    try { Umbrella.ping(); } catch {}
}, 20000).unref();

/* ───────────── Long polling ───────────── */
async function startBot() {
    log('Bot Telegram démarré. WebSocket : 127.0.0.1:' + PORT);
    if (!ALLOWED.size) log('⚠ ALLOWED_IDS vide : tout le monde sera refusé. Écrivez au bot : votre identifiant s\'affichera ici.');
    try { await telegram('deleteWebhook', { drop_pending_updates: false }); } catch (e) { log(e.message); }
    try {
        await telegram('setMyCommands', { commands: [
            { command: 'new', description: 'Nouvelle conversation' }, { command: 'stop', description: 'Arrêter la génération' },
            { command: 'think', description: 'Afficher / masquer la réflexion' }, { command: 'help', description: 'Aide' },
        ] });
    } catch {}
    while (!stopping) {
        try {
            const updates = await telegram('getUpdates', { offset, timeout: 30, allowed_updates: ['message'] });
            for (const update of updates) {
                offset = update.update_id + 1;
                try { await handleMessage(update.message); } catch (e) { log(e.message); }
            }
        } catch (e) {
            log(e.message);
            await sleep(e.retryAfter ? e.retryAfter * 1000 : 3000);
        }
    }
}

function shutdown() {
    if (stopping) return;
    stopping = true;
    log('Arrêt du bot.');
    for (const job of pending.values()) { clearTimeout(job.timer); clearTimeout(job.editTimer); }
    pending.clear();
    try { Umbrella?.close(); } catch {}
    wss.close(() => process.exit(0));
    setTimeout(() => process.exit(0), 1500).unref();
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
wss.on('error', (e) => { log(e.message); process.exit(1); });

startBot();
