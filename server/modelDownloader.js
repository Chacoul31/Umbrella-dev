import fs from "node:fs";
import path from "node:path";
import { pipeline } from "node:stream/promises";
import { Readable, Transform } from "node:stream";

const MODEL_ID = "LiquidAI/LFM2.5-1.2B-Thinking-ONNX";

const ROOT = path.resolve(
  process.cwd(),
  "public/models/Umbrella"
);

const FILES = [
  "config.json",
  "generation_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "onnx/model_q4.onnx",
  "onnx/model_q4.onnx_data",
];

// Fichiers téléchargés seulement s'ils existent dans le dépôt (le modèle de chat est indispensable
// pour construire le prompt correctement avec apply_chat_template)
const OPTIONAL_FILES = [
  "chat_template.jinja",
  "special_tokens_map.json",
  "added_tokens.json",
];

// Fichiers que l'utilisateur modifie à la main (identité, règles) : s'ils existent déjà en local,
// on ne compare PAS leur taille à celle de Hugging Face et on ne les retélécharge jamais.
// Pour revenir à la version d'origine, supprimez le fichier : il sera retéléchargé au prochain lancement.
const USER_FILES = new Set(["tokenizer_config.json", "chat_template.jinja"]);
const hasLocal = (f) => {
  const p = path.join(ROOT, f);
  return fs.existsSync(p) && fs.statSync(p).size > 0;
};

// Fichier écrit après un téléchargement vérifié : { "chemin": taille }.
// Il permet de relancer l'application SANS connexion Internet.
const MANIFEST = path.join(ROOT, ".manifest.json");

function readManifest() {
  try {
    return JSON.parse(fs.readFileSync(MANIFEST, "utf8"));
  } catch {
    return null;
  }
}

function localIsComplete(manifest) {
  if (!manifest) return false;
  const names = Object.keys(manifest);
  if (!FILES.every((f) => names.includes(f))) return false;
  return names.every((f) => {
    const p = path.join(ROOT, f);
    if (USER_FILES.has(f)) return hasLocal(f);
    return fs.existsSync(p) && fs.statSync(p).size === manifest[f];
  });
}

let downloading = false;

export function modelDownloaderPlugin() {
  return {
    name: "local-model-downloader",

    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        if (req.url !== "/__model/download" || req.method !== "POST") {
          return next();
        }

        if (downloading) {
          res.writeHead(409);
          res.end(JSON.stringify({ error: "Téléchargement déjà en cours." }));
          return;
        }

        downloading = true;

        res.writeHead(200, {
          "Content-Type": "application/x-ndjson",
          "Cache-Control": "no-cache",
          "Access-Control-Allow-Origin": "*",
          "Transfer-Encoding": "chunked",
        });

        const send = (data) => {
          if (!res.destroyed) {
            res.write(JSON.stringify(data) + "\n");
          }
        };

        try {
          fs.mkdirSync(ROOT, { recursive: true });

          send({ type: "checking" });

          // 1) Fichiers déjà vérifiés lors d'un téléchargement précédent : aucune connexion nécessaire
          const manifest = readManifest();
          if (localIsComplete(manifest)) {
            for (const f of Object.keys(manifest)) {
              send({ type: "file", file: f, status: "already_exists" });
            }
            send({
              type: "complete",
              message: "Modèle déjà présent localement (aucune connexion nécessaire).",
            });
            res.end();
            return;
          }

          // 2) Sinon on interroge Hugging Face ; si on est hors ligne mais que les fichiers
          //    sont présents (ancienne installation sans manifeste), on les utilise quand même.
          const apiURL =
            `https://huggingface.co/api/models/${MODEL_ID}/tree/main?recursive=true&expand=true`;

          let remoteFiles;

          try {
            const apiResponse = await fetch(apiURL);

            if (!apiResponse.ok) {
              throw new Error("Impossible de récupérer la liste des fichiers Hugging Face.");
            }

            remoteFiles = await apiResponse.json();
          } catch (networkError) {
            const present = FILES.every((f) => {
              const p = path.join(ROOT, f);
              return fs.existsSync(p) && fs.statSync(p).size > 0;
            });

            if (present) {
              send({
                type: "complete",
                message: "Hors ligne : fichiers locaux utilisés (taille non vérifiée).",
              });
              res.end();
              return;
            }

            throw new Error(
              "Pas de connexion et fichiers locaux incomplets : " + networkError.message
            );
          }

          let totalBytes = 0;
          let downloadedBytes = 0;

          const filesToDownload = [];

          const wanted = [
            ...FILES,
            ...OPTIONAL_FILES.filter((f) =>
              remoteFiles.some((item) => item.path === f)
            ),
          ];

          for (const file of wanted) {
            const info = remoteFiles.find(
              (item) => item.path === file
            );

            if (!info || typeof info.size !== "number") {
              throw new Error(`Fichier introuvable sur Hugging Face : ${file}`);
            }

            const destination = path.join(ROOT, file);

            if (
              (USER_FILES.has(file) && hasLocal(file)) ||
              (fs.existsSync(destination) &&
                fs.statSync(destination).size === info.size)
            ) {
              downloadedBytes += info.size;
              send({
                type: "file",
                file,
                status: "already_exists",
              });
            } else {
              totalBytes += info.size;
              filesToDownload.push({
                name: file,
                size: info.size,
              });
            }
          }

          send({
            type: "start",
            totalFiles: wanted.length,
            totalBytes,
          });

          for (const file of filesToDownload) {
            const destination = path.join(ROOT, file.name);
            const temporary = destination + ".part";

            fs.mkdirSync(path.dirname(destination), {
              recursive: true,
            });

            send({
              type: "file",
              file: file.name,
              status: "downloading",
              size: file.size,
            });

            const url =
              `https://huggingface.co/${MODEL_ID}/resolve/main/${file.name}`;

            const response = await fetch(url);

            if (!response.ok || !response.body) {
              throw new Error(`Échec du téléchargement : ${file.name}`);
            }

            let fileBytes = 0;

            const progressStream = new Transform({
              transform(chunk, encoding, callback) {
                fileBytes += chunk.length;
                downloadedBytes += chunk.length;

                send({
                  type: "progress",
                  file: file.name,
                  fileBytes,
                  fileSize: file.size,
                  downloadedBytes,
                  totalBytes: totalBytes,
                  percent: totalBytes
                    ? Math.min(100, (downloadedBytes / (downloadedBytes + totalBytes - downloadedBytes)) * 100)
                    : 100,
                });

                callback(null, chunk);
              },
            });

            await pipeline(
              Readable.fromWeb(response.body),
              progressStream,
              fs.createWriteStream(temporary)
            );

            if (fileBytes !== file.size) {
              fs.rmSync(temporary, { force: true });
              throw new Error(`Taille incorrecte pour ${file.name}`);
            }

            fs.renameSync(temporary, destination);

            send({
              type: "file",
              file: file.name,
              status: "complete",
            });
          }

          // Mémorise les tailles vérifiées pour les prochains lancements hors ligne
          const manifestData = {};
          for (const f of wanted) {
            manifestData[f] = remoteFiles.find((item) => item.path === f).size;
          }
          fs.writeFileSync(MANIFEST, JSON.stringify(manifestData, null, 2));

          send({
            type: "complete",
            message: "Tous les fichiers sont disponibles localement.",
          });

          res.end();

        } catch (error) {
          send({
            type: "error",
            message: error.message,
          });

          res.end();

        } finally {
          downloading = false;
        }
      });
    },
  };
}
