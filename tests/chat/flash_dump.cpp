// flash_dump.cpp - Flash-Next's prompt format against the original: prints text and ids of every request of a file (a JSON list of
// {"request", "generation"}) as one JSON line each, "error" for a refused one; then, for lines {"reply": [ids]}, what the parser
// reads. tests/chat/flash_check.py makes the cases and compares with the checkpoint's chat_template.jinja and tokenizer.json.
//   flash_dump <folder with tiktoken.model and tokenizer_config.json> <cases.json>
#include <cstdio>
#include <string>

#include "src/chat/chat.h"
#include "src/chat/parser.h"
#include "src/json/json.h"
#include "src/json/writer.h"
#include "src/text/tokenizer.h"

int main(int argc, char** argv) {
    using namespace fp4;
    if (argc != 3) return 2;
    text::Tokenizer tok;
    std::string error, in;
    if (!tok.load(argv[1], &error)) return std::fprintf(stderr, "%s\n", error.c_str()), 1;
    std::FILE* f = std::fopen(argv[2], "rb");
    if (!f) return 1;
    char b[65536];
    for (size_t n; (n = std::fread(b, 1, sizeof b, f)) > 0;) in.append(b, n);
    std::fclose(f);
    json::Document d;
    if (!d.parse(in)) return 1;
    chat::Encoder enc(tok);
    chat::Prompt p;
    for (const json::Value& c : d.root().items()) {
        std::string out = "{";
        chat::EncodeOptions eo;
        eo.want_text = true, eo.add_generation_prompt = c["generation"].as_bool();
        if (!enc.encode(c["request"], p, &error, eo)) {
            out += "\"error\": \"" + std::string("refused") + "\"}";
        } else {
            const json::Value t = json::Value::string(p.text);
            out += "\"text\": ";
            json::dump(t, out, {.ensure_ascii = true});
            out += ", \"ids\": [";
            for (size_t i = 0; i < p.ids.size(); ++i) out += (i ? "," : "") + std::to_string(p.ids[i]);
            out += "]}";
        }
        std::puts(out.c_str());
    }
}
