#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

// ================= 1. 极简 JSON "text" 字段提取（支持转义符与 \uXXXX） =================
static void append_utf8(string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FF) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static string parse_json_string(const string& s, size_t& i) {
    // 进入时 s[i] 必须是 '"'
    ++i;
    string out;
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return out;
        if (c == '\\' && i < s.size()) {
            char esc = s[i++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 <= s.size()) {
                        uint32_t cp = 0;
                        bool ok = true;
                        for (int k = 0; k < 4; ++k) {
                            int v = hex_val(s[i + k]);
                            if (v < 0) ok = false;
                            cp = (cp << 4) | (uint32_t)v;
                        }
                        if (ok) {
                            i += 4;
                            // 处理 UTF-16 代理对 (Emoji 等)
                            if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                                uint32_t low = 0;
                                bool ok2 = true;
                                for (int k = 0; k < 4; ++k) {
                                    int v = hex_val(s[i + 2 + k]);
                                    if (v < 0) ok2 = false;
                                    low = (low << 4) | (uint32_t)v;
                                }
                                if (ok2 && low >= 0xDC00 && low <= 0xDFFF) {
                                    i += 6;
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                }
                            }
                            append_utf8(out, cp);
                        }
                    }
                    break;
                }
                default: out.push_back(esc); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

static string extract_json_text(const string& line) {
    size_t i = 0, n = line.size();
    while (i < n) {
        if (line[i] == '"') {
            string tok = parse_json_string(line, i);
            size_t j = i;
            while (j < n && (line[j] == ' ' || line[j] == '\t')) ++j;
            if (j < n && line[j] == ':' && tok == "text") {
                ++j;
                while (j < n && (line[j] == ' ' || line[j] == '\t')) ++j;
                if (j < n && line[j] == '"') {
                    return parse_json_string(line, j);
                }
                return "";
            }
        } else {
            ++i;
        }
    }
    return "";
}

// ================= 2. UTF-8 预切分（与 Python FastBPE 正则 100% 对齐） =================
static int classify_cp(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return 1;
    if (cp >= '0' && cp <= '9') return 2;
    if (cp >= 0x4E00 && cp <= 0x9FFF) return 3;
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
        cp == 0x3000 || cp == 0x00A0) return 4;
    return 5; // 标点/Emoji等单字切开
}

static vector<string> split_chunks(const string& s) {
    vector<string> chunks;
    size_t i = 0, n = s.size();
    int cur_type = 0;
    size_t chunk_start = 0;

    while (i < n) {
        unsigned char b0 = (unsigned char)s[i];
        uint32_t cp = b0;
        size_t len = 1;
        if (b0 < 0x80) {
            len = 1;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((b0 & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
            len = 2;
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((b0 & 0x0F) << 12) | (((unsigned char)s[i + 1] & 0x3F) << 6) | ((unsigned char)s[i + 2] & 0x3F);
            len = 3;
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((b0 & 0x07) << 18) | (((unsigned char)s[i + 1] & 0x3F) << 12) |
                 (((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
            len = 4;
        }

        int t = classify_cp(cp);
        if (t == 5) {
            if (cur_type != 0 && i > chunk_start) {
                chunks.emplace_back(s.substr(chunk_start, i - chunk_start));
            }
            chunks.emplace_back(s.substr(i, len));
            cur_type = 0;
            chunk_start = i + len;
        } else {
            if (cur_type != 0 && t != cur_type) {
                chunks.emplace_back(s.substr(chunk_start, i - chunk_start));
                chunk_start = i;
            } else if (cur_type == 0) {
                chunk_start = i;
            }
            cur_type = t;
        }
        i += len;
    }
    if (cur_type != 0 && chunk_start < n) {
        chunks.emplace_back(s.substr(chunk_start));
    }
    return chunks;
}

static inline uint64_t pack_pair(int a, int b) {
    return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
}

// ================= 3. 训练 BPE 并保存为 Python 兼容的 tokenizer.json =================
static void cmd_train(const string& data_path, const string& out_json, int total_vocab, int sample_lines) {
    int bpe_vocab = total_vocab - 4;
    int num_merges = bpe_vocab - 256;

    ifstream fin(data_path);
    if (!fin) { cerr << "无法打开文件: " << data_path << "\n"; exit(1); }

    unordered_map<string, long long> chunk_counts;
    string line;
    int read_lines = 0;
    while (read_lines < sample_lines && getline(fin, line)) {
        string text = extract_json_text(line);
        if (text.empty()) continue;
        ++read_lines;
        for (const auto& ck : split_chunks(text)) {
            chunk_counts[ck] += 1;
        }
    }

    vector<vector<int>> words;
    vector<long long> freqs;
    words.reserve(chunk_counts.size());
    freqs.reserve(chunk_counts.size());
    for (const auto& kv : chunk_counts) {
        vector<int> ids;
        ids.reserve(kv.first.size());
        for (unsigned char c : kv.first) ids.push_back((int)c);
        words.push_back(move(ids));
        freqs.push_back(kv.second);
    }
    chunk_counts.clear();

    cout << "读取 " << read_lines << " 条文本，切出独立词块 " << words.size()
         << " 种，开始 C++ 极速 BPE 训练 (" << num_merges << " 次合并)...\n";

    unordered_map<uint64_t, long long> stats;
    unordered_map<uint64_t, unordered_set<int>> pair_to_words;
    for (int w_idx = 0; w_idx < (int)words.size(); ++w_idx) {
        const auto& w = words[w_idx];
        long long f = freqs[w_idx];
        for (size_t j = 0; j + 1 < w.size(); ++j) {
            uint64_t p = pack_pair(w[j], w[j + 1]);
            stats[p] += f;
            pair_to_words[p].insert(w_idx);
        }
    }

    // 最大堆 + 惰性删除：每次 O(1) 找出最高频搭档
    priority_queue<pair<long long, uint64_t>> pq;
    for (const auto& kv : stats) {
        pq.push({kv.second, kv.first});
    }

    struct MergeRule { int p0, p1, new_id; };
    vector<MergeRule> merges;
    merges.reserve(num_merges);

    for (int i = 0; i < num_merges; ++i) {
        uint64_t best_key = 0;
        long long best_cnt = 0;
        bool found = false;
        while (!pq.empty()) {
            auto top = pq.top();
            pq.pop();
            auto it = stats.find(top.second);
            if (it != stats.end() && it->second == top.first && top.first > 0) {
                best_key = top.second;
                best_cnt = top.first;
                found = true;
                break;
            }
        }
        if (!found) break;

        int p0 = (int)(best_key >> 32);
        int p1 = (int)(best_key & 0xFFFFFFFF);
        int new_id = 256 + i;
        merges.push_back({p0, p1, new_id});

        auto it_pw = pair_to_words.find(best_key);
        if (it_pw == pair_to_words.end()) continue;
        vector<int> affected(it_pw->second.begin(), it_pw->second.end());
        unordered_set<uint64_t> modified_pairs;

        for (int w_idx : affected) {
            auto& w = words[w_idx];
            long long f = freqs[w_idx];

            for (size_t j = 0; j + 1 < w.size(); ++j) {
                uint64_t p = pack_pair(w[j], w[j + 1]);
                stats[p] -= f;
                modified_pairs.insert(p);
                auto it_set = pair_to_words.find(p);
                if (it_set != pair_to_words.end()) it_set->second.erase(w_idx);
            }

            vector<int> nw;
            nw.reserve(w.size());
            for (size_t j = 0; j < w.size(); ) {
                if (j + 1 < w.size() && w[j] == p0 && w[j + 1] == p1) {
                    nw.push_back(new_id);
                    j += 2;
                } else {
                    nw.push_back(w[j]);
                    j += 1;
                }
            }
            w.swap(nw);

            for (size_t j = 0; j + 1 < w.size(); ++j) {
                uint64_t p = pack_pair(w[j], w[j + 1]);
                stats[p] += f;
                modified_pairs.insert(p);
                pair_to_words[p].insert(w_idx);
            }
        }
        pair_to_words.erase(best_key);

        for (uint64_t p : modified_pairs) {
            if (stats[p] <= 0) stats.erase(p);
            else pq.push({stats[p], p});
        }

        if ((i + 1) % 1000 == 0 || i + 1 == num_merges) {
            cout << "C++ BPE 合并进度: " << (i + 1) << "/" << num_merges << " (最高频次: " << best_cnt << ")\n";
        }
    }

    int sp_start = 256 + (int)merges.size();
    ofstream fout(out_json);
    fout << "{\n  \"merges\": [\n";
    for (size_t i = 0; i < merges.size(); ++i) {
        fout << "    [" << merges[i].p0 << ", " << merges[i].p1 << ", " << merges[i].new_id << "]"
             << (i + 1 < merges.size() ? "," : "") << "\n";
    }
    fout << "  ],\n  \"special_tokens\": {\n";
    fout << "    \"<|pad|>\": " << (sp_start + 0) << ",\n";
    fout << "    \"<|user|>\": " << (sp_start + 1) << ",\n";
    fout << "    \"<|assistant|>\": " << (sp_start + 2) << ",\n";
    fout << "    \"<|endoftext|>\": " << (sp_start + 3) << "\n";
    fout << "  }\n}\n";
    cout << "词表训练完成！已保存至: " << out_json << " (总大小: " << (sp_start + 4) << ")\n";
}

// ================= 4. 多线程极速编码并打包为 out/pretrain_packed.bin =================
static void load_tokenizer_json(const string& json_path, unordered_map<uint64_t, int>& merges, int& eos_id) {
    ifstream fin(json_path);
    if (!fin) { cerr << "无法打开词表: " << json_path << "\n"; exit(1); }
    string content((istreambuf_iterator<char>(fin)), istreambuf_iterator<char>());

    size_t m_pos = content.find("\"merges\"");
    size_t s_pos = content.find("\"special_tokens\"");
    size_t i = m_pos;
    while (i < s_pos) {
        if (content[i] == '[') {
            ++i;
            // 【修复】跳过 Python json.dump(indent=2) 产生的换行和空格！
            while (i < s_pos && (content[i] == ' ' || content[i] == '\t' || content[i] == '\n' || content[i] == '\r')) ++i;
            if (i < s_pos && isdigit((unsigned char)content[i])) {
                char* end = nullptr;
                int p0 = (int)strtol(content.c_str() + i, &end, 10);
                i = (size_t)(end - content.c_str());
                while (i < s_pos && !isdigit((unsigned char)content[i])) ++i;
                int p1 = (int)strtol(content.c_str() + i, &end, 10);
                i = (size_t)(end - content.c_str());
                while (i < s_pos && !isdigit((unsigned char)content[i])) ++i;
                int nid = (int)strtol(content.c_str() + i, &end, 10);
                i = (size_t)(end - content.c_str());
                merges[pack_pair(p0, p1)] = nid;
            }
        } else {
            ++i;
        }
    }

    if (merges.empty()) {
        cerr << "错误：加载到的合并规则为 0 条，请检查 tokenizer.json 格式！\n";
        exit(1);
    }

    size_t e_pos = content.find("\"<|endoftext|>\"", s_pos);
    e_pos = content.find(':', e_pos) + 1;
    while (!isdigit((unsigned char)content[e_pos])) ++e_pos;
    eos_id = stoi(content.substr(e_pos));
    cout << "已加载词表: 合并规则 " << merges.size() << " 条, <|endoftext|>=" << eos_id << "\n";
}

static vector<int16_t> encode_chunk(
    const string& ck, const unordered_map<uint64_t, int>& merges,
    unordered_map<string, vector<int16_t>>& cache
) {
    auto it_c = cache.find(ck);
    if (it_c != cache.end()) return it_c->second;

    vector<int> ids;
    ids.reserve(ck.size());
    for (unsigned char c : ck) ids.push_back((int)c);

    while (ids.size() >= 2) {
        int best_id = numeric_limits<int>::max();
        uint64_t best_key = 0;
        for (size_t j = 0; j + 1 < ids.size(); ++j) {
            uint64_t key = pack_pair(ids[j], ids[j + 1]);
            auto it = merges.find(key);
            if (it != merges.end() && it->second < best_id) {
                best_id = it->second;
                best_key = key;
            }
        }
        if (best_id == numeric_limits<int>::max()) break;
        int p0 = (int)(best_key >> 32);
        int p1 = (int)(best_key & 0xFFFFFFFF);
        vector<int> nw;
        nw.reserve(ids.size());
        for (size_t j = 0; j < ids.size(); ) {
            if (j + 1 < ids.size() && ids[j] == p0 && ids[j + 1] == p1) {
                nw.push_back(best_id);
                j += 2;
            } else {
                nw.push_back(ids[j]);
                j += 1;
            }
        }
        ids.swap(nw);
    }

    vector<int16_t> res(ids.begin(), ids.end());
    if (cache.size() > 300000) cache.clear();
    cache[ck] = res;
    return res;
}

static void cmd_encode(const string& data_path, const string& json_path, const string& out_bin, int max_len) {
    unordered_map<uint64_t, int> merges;
    int eos_id = 0;
    load_tokenizer_json(json_path, merges, eos_id);

    unsigned int n_threads = thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 4;
    cout << "启动 " << n_threads << " 线程并行编码并打包 (块长=" << max_len << ")...\n";

    ifstream fin(data_path);
    ofstream fout(out_bin, ios::binary);
    if (!fin || !fout) { cerr << "文件打开失败！\n"; exit(1); }

    const size_t BATCH_LINES = 80000;
    vector<int16_t> buf;
    size_t total_lines = 0;
    size_t total_chunks = 0;

    while (true) {
        vector<string> lines;
        lines.reserve(BATCH_LINES);
        string line;
        while (lines.size() < BATCH_LINES && getline(fin, line)) {
            lines.push_back(move(line));
        }
        if (lines.empty()) break;

        vector<vector<int16_t>> encoded_lines(lines.size());
        vector<thread> workers;
        for (unsigned int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&, t]() {
                unordered_map<string, vector<int16_t>> local_cache;
                for (size_t idx = t; idx < lines.size(); idx += n_threads) {
                    string text = extract_json_text(lines[idx]);
                    if (text.empty()) continue;
                    vector<int16_t> seq;
                    for (const auto& ck : split_chunks(text)) {
                        auto c_ids = encode_chunk(ck, merges, local_cache);
                        seq.insert(seq.end(), c_ids.begin(), c_ids.end());
                    }
                    seq.push_back((int16_t)eos_id);
                    encoded_lines[idx] = move(seq);
                }
            });
        }
        for (auto& w : workers) w.join();

        for (const auto& seq : encoded_lines) {
            if (!seq.empty()) buf.insert(buf.end(), seq.begin(), seq.end());
        }

        size_t pos = 0;
        size_t block_sz = (size_t)max_len + 1;
        while (pos + block_sz <= buf.size()) {
            fout.write((const char*)&buf[pos], block_sz * sizeof(int16_t));
            pos += (size_t)max_len;
            ++total_chunks;
        }
        if (pos > 0) buf.erase(buf.begin(), buf.begin() + pos);

        total_lines += lines.size();
        cout << "已处理 " << total_lines << " 条 -> 写入 " << total_chunks << " 块\n";
    }
    cout << "C++ 编码打包全部完成！保存至: " << out_bin << " (总块数: " << total_chunks << ")\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        cerr << "用法:\n"
             << "  训练词表: ./bpe_tool --train <pretrain.jsonl> <out/tokenizer.json> [vocab_size=6400] [sample_lines=25000]\n"
             << "  编码打包: ./bpe_tool --encode <pretrain.jsonl> <out/tokenizer.json> <out/pretrain_packed.bin> [max_len=512]\n";
        return 1;
    }
    string mode = argv[1];
    if (mode == "--train" && argc >= 4) {
        int vocab_size = (argc >= 5) ? stoi(argv[4]) : 6400;
        int samples = (argc >= 6) ? stoi(argv[5]) : 25000;
        cmd_train(argv[2], argv[3], vocab_size, samples);
    } else if (mode == "--encode" && argc >= 5) {
        int max_len = (argc >= 6) ? stoi(argv[5]) : 512;
        cmd_encode(argv[2], argv[3], argv[4], max_len);
    } else {
        cerr << "参数不足，请检查命令！\n";
        return 1;
    }
    return 0;
}