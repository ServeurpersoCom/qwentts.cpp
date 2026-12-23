// tts-server.cpp: OpenAI-compatible HTTP server backed by the qwentts
// ABI. Loads a talker + codec once, GPU resident, and serves synthesis over
// POST /v1/audio/speech. The shared core lives in src/tts-server.h ; this
// file only wires the qt_* ABI into the generic adapter.

#include "tts-server.h"

#include "backend.h"
#include "qwen.h"
#include "rvq-file.h"
#include "version.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// Packed .rvq code width, fixed by the Qwen3-TTS 12 Hz codec (2048
// entries per codebook).
static const int RVQ_CODE_BITS = 11;

// One registered cloned voice: the extraction latents in the ABI
// ownership contract (malloc-owned, released by qt_voice_ref_free) plus
// the reference transcript that enables ICL clone mode when present.
struct voice_entry {
    struct qt_voice_ref ref;
    std::string         ref_text;
};

// Registered voices, name keyed. Every access happens under
// g_voices_mutex; the backend side of a registration runs on the
// library compute worker (qt_extract_voice_ref blocks until it lands
// between two engine frames), and the synthesize lookup copies the
// latents out so a concurrent replace or delete never frees buffers a
// running synthesis still reads.
static std::mutex                                   g_voices_mutex;
static std::unordered_map<std::string, voice_entry> g_voices;

// --voices-dir: registered voices kept as files, so they survive a restart.
// A voice is <name>.wav or the <name>.spk / <name>.rvq pair, plus an optional
// <name>.txt with the transcript. Files put there by hand load the same way.
namespace fs = std::filesystem;

static const char * const VOICE_EXTS[] = { ".wav", ".spk", ".rvq", ".txt" };

// Names become file names: lowercase letters, digits, space, dot, dash and
// underscore, starting with a letter or digit. No separators, so nothing
// outside the directory is ever reachable.
static bool voice_name_is_safe(const std::string & s) {
    if (s.empty() || s.size() > 64 || !std::isalnum((unsigned char) s[0]) || s.back() == ' ' || s.back() == '.') {
        return false;
    }
    for (unsigned char c : s) {
        if (c >= 128 || (!std::isalnum(c) && c != ' ' && c != '.' && c != '-' && c != '_')) {
            return false;
        }
    }
    return true;
}

static bool read_file(const fs::path & p, std::string & out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return !f.bad();
}

// Write next to the target then rename over it: a crash or a full disk
// leaves the previous file, never half of the new one.
static bool write_file(const fs::path & p, const std::string & data, std::string & err) {
    fs::path        tmp = p;
    std::error_code ec;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        fs::permissions(tmp, fs::perms::owner_read | fs::perms::owner_write, ec);
        f.write(data.data(), (std::streamsize) data.size());
        f.close();
        if (!f) {
            fs::remove(tmp, ec);
            err = "cannot write " + p.string();
            return false;
        }
    }
    fs::rename(tmp, p, ec);
    if (ec) {
        err = "cannot write " + p.string() + ": " + ec.message();
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

static bool save_voice(const fs::path & dir, const tts_voice_upload & up, std::string & err) {
    const std::pair<const char *, const std::string *> files[] = {
        { ".wav", &up.wav      },
        { ".spk", &up.spk      },
        { ".rvq", &up.rvq      },
        { ".txt", &up.ref_text }
    };
    for (const auto & f : files) {
        if (!f.second->empty() && !write_file(dir / (up.name + f.first), *f.second, err)) {
            return false;
        }
    }
    // Drop what the previous version of this voice had and this one hasn't.
    for (const auto & f : files) {
        std::error_code ec;
        if (f.second->empty() && !fs::remove(dir / (up.name + f.first), ec) && ec) {
            err = "cannot remove an old file of this voice: " + ec.message();
            return false;
        }
    }
    return true;
}

// The voices in the directory, by name. Runs of whitespace in a transcript
// become one space.
static std::vector<tts_voice_upload> read_voices(const fs::path & dir) {
    std::vector<tts_voice_upload> out;
    std::error_code               ec;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        const std::string ext  = e.path().extension().string();
        const std::string stem = e.path().stem().string();
        if (!e.is_regular_file(ec) || (ext != ".wav" && ext != ".spk")) {
            continue;
        }
        tts_voice_upload up;
        up.name   = tts_voice_name(stem.c_str());
        auto file = [&](const char * x) {
            return dir / (stem + x);
        };
        if (ext == ".spk" && fs::exists(file(".wav"), ec)) {
            continue;
        }
        bool ok = voice_name_is_safe(up.name) &&
                  (ext == ".wav" ? read_file(e.path(), up.wav) :
                                   read_file(e.path(), up.spk) && read_file(file(".rvq"), up.rvq));
        if (!ok) {
            fprintf(stderr, "[Server] skipped voice file %s: unusable name or unreadable\n", e.path().string().c_str());
            continue;
        }
        std::string text;
        if (read_file(file(".txt"), text)) {
            for (unsigned char c : text) {
                if (!std::isspace(c)) {
                    up.ref_text += (char) c;
                } else if (!up.ref_text.empty() && up.ref_text.back() != ' ') {
                    up.ref_text += ' ';
                }
            }
            if (!up.ref_text.empty() && up.ref_text.back() == ' ') {
                up.ref_text.pop_back();
            }
        }
        out.push_back(std::move(up));
    }
    std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) { return a.name < b.name; });
    return out;
}

static void print_usage(const char * prog) {
    fprintf(stderr, "qwentts.cpp %s\n\n", QWEN_VERSION);
    fprintf(stderr,
            "Usage: %s --model <gguf> --codec <gguf> [options]\n\n"
            "Required:\n"
            "  --model <gguf>          Talker LM GGUF (qwen-talker-*.gguf)\n"
            "  --codec <gguf>          Codec GGUF (qwen-tokenizer-*.gguf)\n\n"
            "Optional:\n"
            "  --device <name>         Compute device: CUDA0, Vulkan0, MTL0, CPU...\n"
            "                          (default: best available)\n"
            "  --alias <name>          Report this model id instead of the GGUF file name\n"
            "  --host <ip>             Listen address (default: 127.0.0.1)\n"
            "  --port <n>              Listen port (default: 8080)\n"
            "  --lang <name>           Language label when a request omits one (default: auto)\n"
            "  --max-batch <n>         Concurrent requests batched on the GPU (default: 1)\n"
            "  --no-fa                 Disable flash attention\n"
            "  --clamp-fp16            Clamp hidden states to FP16 range\n"
            "  --codec-chunk-dur <f>   Codec decode chunk duration in seconds, wav responses (default: 24.0)\n"
            "  --voices-dir <path>     Keep registered voices in this directory and load them at start\n",
            prog);
}

// Trim a path down to its file name for the reported model id.
static std::string basename_of(const char * path) {
    std::string s = path;
    size_t      p = s.find_last_of("/\\");
    return p == std::string::npos ? s : s.substr(p + 1);
}

int main(int argc, char ** argv) {
    const char *  talker_path = NULL;
    const char *  codec_path  = NULL;
    const char *  device      = NULL;
    std::string   model_alias;
    std::string   lang = "auto";
    std::string   voices_dir;
    server_config cfg;
    bool          use_fa          = true;
    bool          clamp_fp16      = false;
    int           max_batch       = 1;
    // Chunk sentinel : qt_init resolves a non positive value to the
    // library default.
    float         codec_chunk_dur = 0.0f;

    for (int i = 1; i < argc; i++) {
        const char * arg = argv[i];
        if (!std::strcmp(arg, "--model") && i + 1 < argc) {
            talker_path = argv[++i];
        } else if (!std::strcmp(arg, "--codec") && i + 1 < argc) {
            codec_path = argv[++i];
        } else if (!std::strcmp(arg, "--device") && i + 1 < argc) {
            device = argv[++i];
        } else if (!std::strcmp(arg, "--alias") && i + 1 < argc) {
            model_alias = argv[++i];
        } else if (!std::strcmp(arg, "--host") && i + 1 < argc) {
            cfg.host = argv[++i];
        } else if (!std::strcmp(arg, "--port") && i + 1 < argc) {
            cfg.port = std::atoi(argv[++i]);
        } else if (!std::strcmp(arg, "--lang") && i + 1 < argc) {
            lang = argv[++i];
        } else if (!std::strcmp(arg, "--no-fa")) {
            use_fa = false;
        } else if (!std::strcmp(arg, "--clamp-fp16")) {
            clamp_fp16 = true;
        } else if (!std::strcmp(arg, "--max-batch") && i + 1 < argc) {
            max_batch = std::atoi(argv[++i]);
        } else if (!std::strcmp(arg, "--codec-chunk-dur") && i + 1 < argc) {
            codec_chunk_dur = (float) std::atof(argv[++i]);
        } else if (!std::strcmp(arg, "--voices-dir") && i + 1 < argc) {
            voices_dir = argv[++i];
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!talker_path || !codec_path) {
        print_usage(argv[0]);
        return 1;
    }
    if (device && !backend_check_device(device)) {
        print_usage(argv[0]);
        return 1;
    }

    if (!voices_dir.empty()) {
        std::error_code ec;
        fs::create_directories(voices_dir, ec);
        if (!fs::is_directory(voices_dir, ec)) {
            fprintf(stderr, "[Server] FATAL: --voices-dir %s is not a directory\n", voices_dir.c_str());
            return 1;
        }
    }

    struct qt_init_params iparams;
    qt_init_default_params(&iparams);
    iparams.talker_path     = talker_path;
    iparams.codec_path      = codec_path;
    iparams.use_fa          = use_fa;
    iparams.clamp_fp16      = clamp_fp16;
    iparams.max_batch       = max_batch;
    iparams.codec_chunk_sec = codec_chunk_dur;
    iparams.device          = device;

    struct qt_context * q = qt_init(&iparams);
    if (!q) {
        fprintf(stderr, "[Server] FATAL: %s\n", qt_last_error());
        return 1;
    }

    tts_backend be;
    be.model_id = model_alias.empty() ? basename_of(talker_path) : model_alias;
    int n       = qt_n_speakers(q);
    for (int i = 0; i < n; i++) {
        be.voices.push_back(qt_speaker_name(q, i));
    }

    // Voice registry: POST /v1/audio/voices stores a cloned voice either from a
    // WAV (server side extraction through qt_extract_voice_ref) or from
    // pre-extracted .spk / .rvq payloads. Re-registering a name replaces
    // the previous entry. Only base models synthesize from a voice
    // reference, so both payloads are refused on any other model type.
    // `save` keeps the voice in --voices-dir as well; off while loading it.
    auto add_voice = [q, &voices_dir](const tts_voice_upload & up, bool save, std::string & err) -> bool {
        if (save && !voice_name_is_safe(up.name)) {
            err = "'name' may have letters, digits, spaces and . - _ (at most 64), starting with a letter or digit";
            return false;
        }
        const std::string mt = qt_model_type(q);
        if (mt != "base") {
            err = "voice registration is only valid for base models (loaded: " + mt + ")";
            return false;
        }

        voice_entry entry;
        entry.ref      = {};
        entry.ref_text = up.ref_text;

        if (!up.wav.empty()) {
            int     T   = 0;
            float * pcm = audio_read_mono_buf((const uint8_t *) up.wav.data(), up.wav.size(), 24000, &T);
            if (!pcm) {
                err = "cannot decode the WAV payload";
                return false;
            }
            enum qt_status rc = qt_extract_voice_ref(q, pcm, T, &entry.ref);
            free(pcm);
            if (rc != QT_STATUS_OK) {
                err = qt_last_error();
                return false;
            }
        } else {
            if (up.spk.size() % sizeof(float) != 0 || up.spk.empty()) {
                err = "'spk_b64' must decode to a positive multiple of 4 bytes";
                return false;
            }
            std::vector<int32_t> codes;
            int                  ref_T = 0;
            const int            K     = qt_num_codebooks(q);
            if (!rvq_read_buf((const uint8_t *) up.rvq.data(), up.rvq.size(), K, RVQ_CODE_BITS, codes, &ref_T)) {
                err = "'rvq_b64' does not decode to a valid packed code stream";
                return false;
            }
            entry.ref.ref_spk_dim = (int) (up.spk.size() / sizeof(float));
            entry.ref.ref_spk_emb = (float *) malloc(up.spk.size());
            std::memcpy(entry.ref.ref_spk_emb, up.spk.data(), up.spk.size());
            entry.ref.ref_T         = ref_T;
            entry.ref.num_codebooks = K;
            entry.ref.ref_codes     = (int32_t *) malloc(codes.size() * sizeof(int32_t));
            std::memcpy(entry.ref.ref_codes, codes.data(), codes.size() * sizeof(int32_t));
        }

        // Saved under the lock, so the files and the registry agree when two
        // clients register or delete the same name at once.
        std::lock_guard<std::mutex> lock(g_voices_mutex);
        if (save && !save_voice(voices_dir, up, err)) {
            qt_voice_ref_free(&entry.ref);
            return false;
        }
        auto it = g_voices.find(up.name);
        if (it != g_voices.end()) {
            qt_voice_ref_free(&it->second.ref);
            g_voices.erase(it);
        }
        fprintf(stderr, "[Server] voice '%s' registered (T=%d, ref_text=%s)\n", up.name.c_str(), entry.ref.ref_T,
                entry.ref_text.empty() ? "no" : "yes");
        g_voices.emplace(up.name, std::move(entry));
        return true;
    };

    be.voices_saved   = !voices_dir.empty();
    be.register_voice = [add_voice, &voices_dir](const tts_voice_upload & up, std::string & err) -> bool {
        return add_voice(up, !voices_dir.empty(), err);
    };

    be.remove_voice = [&voices_dir](const std::string & name) -> bool {
        std::lock_guard<std::mutex> lock(g_voices_mutex);
        auto                        it = g_voices.find(name);
        if (it == g_voices.end()) {
            return false;
        }
        if (!voices_dir.empty()) {
            // By scanning, since a file put there by hand may have capitals.
            std::vector<fs::path> files;
            for (const auto & e : fs::directory_iterator(voices_dir)) {
                const std::string ext = e.path().extension().string();
                if (tts_voice_name(e.path().stem().string().c_str()) == name &&
                    std::find(std::begin(VOICE_EXTS), std::end(VOICE_EXTS), ext) != std::end(VOICE_EXTS)) {
                    files.push_back(e.path());
                }
            }
            for (const auto & f : files) {
                fs::remove(f);  // throws: a 500, rather than "deleted" for a voice that would come back
            }
        }
        qt_voice_ref_free(&it->second.ref);
        g_voices.erase(it);
        return true;
    };

    be.registered_voices = []() -> std::vector<std::string> {
        std::lock_guard<std::mutex> lock(g_voices_mutex);
        std::vector<std::string>    names;
        names.reserve(g_voices.size());
        for (const auto & kv : g_voices) {
            names.push_back(kv.first);
        }
        return names;
    };

    // pcm drives the streaming pipeline : on_chunk routes each decoded
    // frame to the shared sink for lowest latency. wav leaves on_chunk
    // unset so the pipeline runs the buffered chunked codec path (batch
    // decode, talker uninterrupted) and the whole utterance pushes to
    // the sink once. A registered voice wins over a model speaker of
    // the same name and injects the pre-extracted reference latents. A
    // name matching neither is rejected instead of silently generating
    // voiceless.
    be.synthesize = [q, &lang](const tts_request & req, const tts_sink & sink, std::string & err) -> int {
        struct qt_tts_params p;
        qt_tts_default_params(&p);
        p.text = req.input.c_str();
        p.lang = req.lang.empty() ? lang.c_str() : req.lang.c_str();

        // Copy the registered voice latents out under the lock: the
        // synthesis may run for seconds while another connection
        // replaces or deletes the entry.
        std::vector<float>   voice_spk;
        std::vector<int32_t> voice_codes;
        std::string          voice_ref_text;
        int                  voice_ref_T = 0;
        bool                 have_voice  = false;
        if (!req.voice.empty()) {
            std::lock_guard<std::mutex> lock(g_voices_mutex);
            auto                        vit = g_voices.find(req.voice);
            if (vit != g_voices.end()) {
                const voice_entry & v = vit->second;
                have_voice            = true;
                voice_spk.assign(v.ref.ref_spk_emb, v.ref.ref_spk_emb + v.ref.ref_spk_dim);
                if (!v.ref_text.empty() && v.ref.ref_codes) {
                    voice_codes.assign(v.ref.ref_codes,
                                       v.ref.ref_codes + (size_t) v.ref.num_codebooks * (size_t) v.ref.ref_T);
                    voice_ref_T    = v.ref.ref_T;
                    voice_ref_text = v.ref_text;
                }
            }
        }
        if (have_voice) {
            p.ref_spk_emb = voice_spk.data();
            p.ref_spk_dim = (int) voice_spk.size();
            if (!voice_codes.empty()) {
                p.ref_codes = voice_codes.data();
                p.ref_T     = voice_ref_T;
                p.ref_text  = voice_ref_text.c_str();
            }
        } else if (!req.voice.empty() && qt_n_speakers(q) > 0) {
            p.speaker = req.voice.c_str();
        } else if (!req.voice.empty()) {
            err = "unknown voice '" + req.voice + "'";
            return (int) QT_STATUS_INVALID_PARAMS;
        }
        if (!req.instructions.empty()) {
            p.instruct = req.instructions.c_str();
        }

        // Sampling overrides ride straight into the ABI, each field
        // driving its own stack. A temperature of zero selects greedy
        // decoding on that stack.
        p.seed = req.seed;
        if (req.max_new_tokens != -1) {
            p.max_new_tokens = req.max_new_tokens;
        }
        if (req.top_k != -1) {
            p.top_k = req.top_k;
        }
        if (!std::isnan(req.temperature)) {
            p.temperature = req.temperature;
        }
        if (!std::isnan(req.top_p)) {
            p.top_p = req.top_p;
        }
        if (req.subtalker_top_k != -1) {
            p.subtalker_top_k = req.subtalker_top_k;
        }
        if (!std::isnan(req.subtalker_temperature)) {
            p.subtalker_temperature = req.subtalker_temperature;
        }
        if (!std::isnan(req.subtalker_top_p)) {
            p.subtalker_top_p = req.subtalker_top_p;
        }
        if (!std::isnan(req.repetition_penalty)) {
            p.repetition_penalty = req.repetition_penalty;
        }

        // Trampoline : the C ABI on_chunk forwards to the C++ sink.
        const tts_sink * sink_ptr = &sink;
        if (req.format == "pcm") {
            p.on_chunk = [](const float * s, int ns, void * u) -> bool {
                return (*static_cast<const tts_sink *>(u))(s, ns);
            };
            p.on_chunk_user_data = (void *) sink_ptr;
        }

        struct qt_audio out = {};
        enum qt_status  rc  = qt_synthesize(q, &p, &out);
        if (rc == QT_STATUS_OK && p.on_chunk == NULL && out.n_samples > 0) {
            sink(out.samples, out.n_samples);
        }
        qt_audio_free(&out);
        if (rc != QT_STATUS_OK) {
            err = qt_last_error();
            return (int) rc;
        }
        return 0;
    };

    if (!voices_dir.empty()) {
        for (const tts_voice_upload & up : read_voices(voices_dir)) {
            std::string err;
            if (!add_voice(up, false, err)) {
                fprintf(stderr, "[Server] voice '%s' not loaded: %s\n", up.name.c_str(), err.c_str());
            }
        }
    }

    int rc = tts_server_run(be, cfg);
    qt_free(q);
    return rc;
}
