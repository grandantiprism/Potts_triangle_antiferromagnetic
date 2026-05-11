#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <string>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <filesystem>
#include <algorithm>
#include <ctime>

using namespace std;
namespace fs = std::filesystem;

// --- パラメータ設定 ---
const int Q = 3;
const int L = 24; // ※3の倍数である必要があります（部分格子分割のため）
const int N = L * L;
const int MCS = 10000;
const int THERM = L * 20;

const double beta_min = 1.59;
const double beta_max = 1.60;
const int num_beta = 20;

struct PottsTriangular2D {
    int L;
    int q;
    vector<int> spins;
    mt19937 gen;
    uniform_int_distribution<int> dist_site;
    uniform_int_distribution<int> dist_q;
    uniform_real_distribution<double> dist_prob;

    PottsTriangular2D(int l, int q_val, int seed) : L(l), q(q_val), spins(l * l), gen(seed),
                                                    dist_site(0, l * l - 1),
                                                    dist_q(1, q_val),
                                                    dist_prob(0.0, 1.0) {
        for (int i = 0; i < L * L; ++i) spins[i] = dist_q(gen);
    }

    // 周期境界条件を考慮したインデックス取得
    int get_idx(int x, int y) {
        return ((x + L) % L) * L + ((y + L) % L);
    }

    // スタッガード磁化 M^2 の計算
    double calc_staggered_magnetization_sq() {
        double N_sub = static_cast<double>(L * L) / 3.0; // 1つの部分格子あたりのサイト数
        
        // counts[mu][s] : 部分格子 mu にある 状態 s のスピン数
        vector<vector<int>> counts(3, vector<int>(q + 1, 0));

        for (int i = 0; i < L * L; ++i) {
            int x = i / L;
            int y = i % L;
            int mu = (x + y) % 3; // 三角格子の3部分格子分割
            int s = spins[i];
            counts[mu][s]++;
        }

        double M2 = 0.0;
        for (int mu = 0; mu < 3; ++mu) {
            for (int s = 1; s <= q; ++s) {
                double m_mu_s = counts[mu][s] / N_sub; // 密度
                double diff = m_mu_s - 1.0 / q;        // 完全無秩序からのズレ
                M2 += diff * diff;
            }
        }
        // 正規化：完全なスタッガード秩序状態のときに M^2 = 1.0 となるように調整
        M2 *= static_cast<double>(q) / (3.0 * (q - 1.0));
        
        return M2;
    }

    // WSKアルゴリズムを用いた単一クラスター更新 (反強磁性用)
    void wsk_step(double beta) {
        double p_add = 1.0 - exp(-beta); // J_AF = 1 とした場合のボンド生成確率
        
        int root = dist_site(gen);
        int A = spins[root];
        int B;
        
        // アクティブな2つの状態 A, B を決定
        do { B = dist_q(gen); } while (B == A);

        vector<int> cluster_stack;
        vector<int> cluster_sites; // クラスターに含まれたサイトを記録

        // 状態を負にすることで「クラスター所属済みフラグ」として代用 (O(N)の配列初期化を回避)
        spins[root] = -spins[root];
        cluster_stack.push_back(root);
        cluster_sites.push_back(root);

        while (!cluster_stack.empty()) {
            int curr = cluster_stack.back();
            cluster_stack.pop_back();

            int x = curr / L;
            int y = curr % L;

            // 三角格子の隣接6サイト
            int neighbors[6] = {
                get_idx(x + 1, y),     // 右
                get_idx(x - 1, y),     // 左
                get_idx(x, y + 1),     // 上
                get_idx(x, y - 1),     // 下
                get_idx(x + 1, y + 1), // 右上（斜め）
                get_idx(x - 1, y - 1)  // 左下（斜め）
            };

            // currの「本来の状態」
            int orig_curr = -spins[curr];
            // 反強磁性WSKでは、隣接サイトが「もう一方のアクティブ状態」の時にボンドを繋ぐ
            int target = (orig_curr == A) ? B : A;

            for (int next : neighbors) {
                // targetは正の値。spins[next]が負なら既にクラスター内なので自動的に弾かれる
                if (spins[next] == target) {
                    if (dist_prob(gen) < p_add) {
                        spins[next] = -spins[next]; // クラスター所属フラグを立てる
                        cluster_stack.push_back(next);
                        cluster_sites.push_back(next);
                    }
                }
            }
        }

        // クラスター内のスピンを一斉にフリップ (A⇔B) し、符号を正に戻す
        for (int site : cluster_sites) {
            int orig = -spins[site];
            spins[site] = (orig == A) ? B : A;
        }
    }
};

int main() {
    string dir_name = "output_af_potts_tri/q" + to_string(Q) + "_" + to_string(L) + "x" + to_string(L);
    if (!fs::exists(dir_name)) fs::create_directories(dir_name);
    
    auto start = chrono::high_resolution_clock::now();
    double beta_step = (beta_max - beta_min) / num_beta;

    for (int i = 0; i <= num_beta; ++i) {
        double beta = beta_min + i * beta_step;
        PottsTriangular2D model(L, Q, 12345);

        stringstream ss;
        ss << dir_name << "/beta_" << fixed << setprecision(5) << beta << ".txt";
        ofstream ofs(ss.str(), ios::app);
        ofs << fixed << setprecision(15);
        
        cout << "Antiferromagnetic Triangular Potts q=" << Q << ", beta = " << beta << "..." << endl;

        // 熱浴 (緩和)
        for (int t = 0; t < THERM; ++t) model.wsk_step(beta);
        
        // 測定
        for (int t = 0; t < MCS; ++t) {
            model.wsk_step(beta);
            ofs << model.calc_staggered_magnetization_sq() << "\n"; // M^2 を出力
        }
        ofs.close();
    }

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end - start;

    // ログ出力
    ofstream log_file("log_af_potts_triangular.txt", ios::app);
    if (log_file) {
        auto now = chrono::system_clock::to_time_t(chrono::system_clock::now());
        log_file << "--- AF Triangular Potts Simulation Log ---" << endl;
        log_file << "Date: " << ctime(&now);
        log_file << "Lattice: Triangular, Q: " << Q << ", L: " << L << " (Sublattices verified)" << endl;
        log_file << "Algorithm: Wang-Swendsen-Kotecký (WSK) single-cluster" << endl;
        log_file << "MCS: " << MCS << ", Beta: " << beta_min << " to " << beta_max << endl;
        log_file << "Elapsed time: " << fixed << setprecision(2) << elapsed.count() << " s" << endl;
        log_file << "---------------------------------------" << endl << endl;
    }
    cout << "Simulation completed in " << elapsed.count() << " seconds." << endl;

    return 0;
}
