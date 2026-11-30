# Umbrella

Assistant de chat qui tourne **entièrement dans le navigateur** : le modèle
[LiquidAI LFM2.5-1.2B-Thinking](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-ONNX) (ONNX, q4) est exécuté en WebGPU par
onnxruntime-web. Aucune donnée n'est envoyée à un service de chat : les conversations restent dans le `localStorage` du navigateur.

L'application est un **seul fichier React** (`Umbrella.jsx`). Un petit serveur Node (plugins Vite, sans dépendance supplémentaire)
fournit la recherche web, le téléchargement du modèle et l'exécution de code. Un pont optionnel relie Umbrella à Telegram.

> Un modèle de 1,2 milliard de paramètres se trompe facilement. Umbrella limite le problème avec du code déterministe
> (calcul exact, citations de rôles, algèbre linéaire) et des sources web lues pour de vrai, mais il peut rester faux.
> Vérifiez ce qui compte.

## Fonctionnalités

* **Chat local** en streaming, avec affichage du raisonnement (`<think>`) repliable.
* **Recherche web** (bouton 🌐, désactivé par défaut) : le serveur classe la question, cherche, lit les pages, classe les paragraphes
(BM25) et donne au modèle un contexte court avec ses sources. Sans le bouton, le modèle répond seul.
* **Calculs exacts** : arithmétique, dérivées, algèbre linéaire (matrices, valeurs propres) en rationnels exacts, sans passer par le modèle.
* **Exécution de code JavaScript** (bouton ▶ sous les blocs `js`) dans un bac à sable Node. Désactivée par défaut.
* **Mémoire durable** : faits retenus sur l'utilisateur, consultables et effaçables dans le panneau Mémoire.
* **Point de contrôle de conversation** : un état de la conversation construit sans le modèle, pour qu'il ne perde pas le fil.
* **Pont Telegram** : discutez avec le modèle chargé dans l'onglet Umbrella, en streaming, depuis Telegram.
* Thèmes, taille de police, import/export de conversations, impression, lecture vocale.

## Prérequis

* **Node.js 20 ou plus récent**.
* Un navigateur avec **WebGPU** (Chrome ou Edge récents) et une carte graphique capable de charger environ 850 Mo de poids.
* Une connexion Internet au premier lancement (téléchargement du modèle, puis bibliothèques via CDN).

## Installation

```bash
npm install
npm run dev
```

Ouvrez l'adresse affichée par Vite (en général `http://localhost:5173`). Au premier lancement, le modèle est téléchargé dans
`public/models/LiquidAI/LFM2.5-1.2B-Thinking-ONNX/` (config, tokenizer et `model\_q4.onnx\_data`, environ 850 Mo), puis chargé en mémoire GPU
(1 à 2 minutes la première fois).

### Brancher les plugins dans `vite.config.js`

```js
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import webSearch from "./server/vite-plugin-websearch.js";
import { modelDownloaderPlugin } from "./server/modelDownloader.js";

export default defineConfig({
  plugins: \[react(), webSearch(), modelDownloaderPlugin()],
});
```

## Structure du projet

```
Umbrella.jsx                       toute l'interface + le worker du modèle
server/
  vite-plugin-websearch.js      routes /\_\_web/search, /\_\_web/context, /\_\_web/agent, /\_\_run
  modelDownloader.js            téléchargement du modèle (/\_\_model/download)
public/models/LiquidAI/LFM2.5-1.2B-Thinking-ONNX/
  tokenizer.json, tokenizer\_config.json, chat\_template.jinja, onnx/…
telegram.js                     pont Telegram ⇄ Umbrella (optionnel)
.env                            clés et réglages (voir plus bas)
```

## Identité et règles du modèle : `chat\_template.jinja`

Le nom, la langue et les règles d'Umbrella ne sont **pas** dans le code JSX. Ils sont dans le début de `chat\_template.jinja` :

* `ident\_rules` : texte ajouté au message système.
* `ident\_reminder` : rappel ajouté à la fin du dernier message de l'utilisateur.

Règles d'édition :

* Chaque texte reste sur **une seule ligne**, sans guillemet double `"` à l'intérieur. Les retours à la ligne s'écrivent `\\n`.
* `chat\_template.jinja` a la **priorité** sur la clé `chat\_template` de `tokenizer\_config.json`. Modifiez uniquement le `.jinja`.
* Après une modification, rechargez la page avec **Ctrl+Maj+R** et ouvrez une nouvelle conversation.
* Le modèle peut quand même se laisser influencer par un message insistant (changement de nom, demande de prompt). Un petit modèle
suit surtout la dernière consigne ; évitez les règles qui lui disent d'accepter ce que l'utilisateur affirme.

### Le téléchargeur ne doit pas écraser vos modifications

`server/modelDownloader.js` compare les tailles locales à celles de Hugging Face. Les fichiers listés dans `USER\_FILES`
(`tokenizer\_config.json` et `chat\_template.jinja`) sont **conservés tels quels** s'ils existent. Pour revenir à la version d'origine,
supprimez le fichier : il sera retéléchargé au prochain lancement.

## Recherche web

Le bouton 🌐 de la zone de saisie active la recherche pour le message suivant. Sources, dans l'ordre :

1. **Brave Search**, si `BRAVE\_API\_KEY` est défini (recommandé : DuckDuckGo bloque souvent les requêtes automatiques avec un captcha).
2. **DuckDuckGo** (page HTML, sans clé).
3. **Wikipédia** et **MDN** en renfort selon le type de question.

Le serveur ne lit que des pages publiques (les adresses locales et privées sont refusées).

## Exécution de code (bouton ▶)

Désactivée par défaut. Pour l'activer, dans `.env` :

```
Umbrella\_RUN=1
# Dossier lisible par le code exécuté (lecture seule). Vide = aucun accès aux fichiers.
Umbrella\_RUN\_DIR=./sandbox
```

Le code s'exécute dans un processus Node avec le modèle de permissions (`--permission`, lecture seule sur `Umbrella\_RUN\_DIR`),
avec limite de durée. Le réseau n'est pas bloqué par ce mécanisme : n'activez cette option que sur une machine de confiance.

## Pont Telegram (optionnel)

```
Telegram ──► telegram.js ──WebSocket local──► page Umbrella (modèle chargé) ──► réponse en streaming
```

1. Créez un bot avec **@BotFather** et récupérez le jeton.
2. Installez la dépendance : `npm i ws`.
3. Dans `.env` :

```
   TELEGRAM\_BOT\_TOKEN=123456:ABC...
   ALLOWED\_IDS=12345678
   Umbrella\_WS\_PORT=5174
   Umbrella\_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
   ```

4. Lancez `npm run dev`, ouvrez l'onglet Umbrella (modèle chargé), puis `node telegram.js`.

Sans `ALLOWED\_IDS`, le bot refuse tout le monde et affiche l'identifiant de l'expéditeur dans la console et dans le chat, pour que vous le
recopiez dans `.env` (liste séparée par des virgules). Le WebSocket n'accepte que les origines listées dans `Umbrella\_ORIGINS`, et une seule
connexion à la fois. Pour désactiver le pont côté interface, mettez `BRIDGE\_URL = ""` dans `Umbrella.jsx`.

## Réglages principaux (haut de `Umbrella.jsx`)

|Constante|Rôle|
|-|-|
|`MODEL\_ID` / `MODEL\_PATH`|Modèle utilisé et dossier local où il est servi.|
|`ORT\_URL`, `TRANSFORMERS\_URL`|Bibliothèques chargées par le worker (CDN, ou copie locale).|
|`USE\_CONTEXT\_SERVER`|`true` : le serveur Node prépare le contexte web ; `false` : ancien fonctionnement à règles.|
|`BRIDGE\_URL`|Adresse du pont Telegram ; `""` pour le désactiver.|
|`HAS\_SERVER`|`false` : le modèle tourne dans le navigateur.|

## Variables d'environnement (`.env`)

|Variable|Rôle|
|-|-|
|`BRAVE\_API\_KEY`|Clé Brave Search (facultative, jamais dans le code du navigateur).|
|`Umbrella\_RUN`, `Umbrella\_RUN\_DIR`|Activation et dossier lisible du bouton ▶.|
|`TELEGRAM\_BOT\_TOKEN`|Jeton du bot Telegram.|
|`ALLOWED\_IDS`|Identifiants Telegram autorisés, séparés par des virgules.|
|`Umbrella\_WS\_PORT`, `Umbrella\_ORIGINS`|Port et origines autorisées du pont.|

Ne publiez jamais votre `.env`.

## Dépannage

* **Page blanche** : ouvrez la console (F12) et le terminal Vite, la première erreur rouge indique le fichier fautif. Causes déjà
rencontrées : un identifiant déclaré deux fois, ou des composants React renommés en minuscules (`<UmbrellaApp />` au lieu de `<UmbrellaApp />`).
* **« WebGPU indispo »** : utilisez Chrome ou Edge récents, et vérifiez `chrome://gpu`.
* **Le template revient à l'original** : vérifiez que `server/modelDownloader.js` contient `USER\_FILES`, et que `chat\_template.jinja`
existe dans le dossier du modèle.
* **Le template ne se charge pas** : un `tokenizer\_config.json` doit rester du JSON valide (chaque `"` et chaque retour à la ligne échappés
dans `chat\_template`). Le plus sûr est de ne modifier que le `.jinja`.
* **La recherche web ne renvoie rien** : définissez `BRAVE\_API\_KEY`.
* **Le pont Telegram ne répond pas** : vérifiez que l'onglet Umbrella est ouvert avec le modèle chargé et que `Umbrella\_ORIGINS` contient
l'adresse exacte de la page.

