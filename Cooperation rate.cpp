#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <random>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <algorithm>

// 参数设置
#define L 100
#define SIZE (L * L)
#define K 0.1
#define K1 0.1
#define K2 0.5
#define ITER 30000
#define avg_ITER 100
#define AVERAGE 10

#define NEIGHBORS 4

std::random_device rd;
std::mt19937 gen(rd());

typedef struct {
    int strategy;       // 0: defector, 1: cooperator
    double total_payoff;
    double avg_payoff;
    float age;
    int perception;     // 0: PDG player, 1: SDG player
    int type;           // 0: imitators, 1: conformist
} Player;

// initialize strategy
void init_strategy(Player players[SIZE]) {
    for (int i = 0; i < SIZE; i++) {
        players[i].strategy = rand() % 2;
    }
}

// initialize perceptions of social dilemmas
void init_game(Player players[SIZE]) {
    for (int i = 0; i < SIZE; i++) {
        players[i].perception = rand() % 2;
    }
}

// initialize perceptions of payoffs
void init_type(Player players[SIZE], float v) {
    std::uniform_real_distribution<> dis(0.0, 1.0);
    for (int i = 0; i < SIZE; i++) {
        double random_number = dis(gen);
        players[i].type = (random_number < v) ? 1 : 0;
    }
}

// initialize age, total payoff, average accumulated payoff
void init(Player players[SIZE]) {
    for (int i = 0; i < SIZE; i++) {
        players[i].age = 0;
        players[i].total_payoff = 0;
        players[i].avg_payoff = 0;
    }
}

// update payoff
float update_payoff(Player players[SIZE], int neighbors[SIZE][NEIGHBORS], int i, float theta, float b) {
    float payoff = 0;
    int is_SDG = players[i].perception == 1;
    for (int j = 0; j < NEIGHBORS; j++) {
        int neighbor = neighbors[i][j];
        if (players[i].strategy == 1 && players[neighbor].strategy == 1) {
            payoff += 1;
        }
        else if (players[i].strategy == 0 && players[neighbor].strategy == 1) {
            payoff += b;
        }
        else if (players[i].strategy == 1 && players[neighbor].strategy == 0) {
            payoff += (is_SDG ? theta : -theta);
        }
    }
    return payoff;
}

// update the strategy of comformists
void update_con_strategy(Player players[SIZE], int neighbors[SIZE][NEIGHBORS], int i, float theta, float b) {
    players[i].age += 1;
    float Px = update_payoff(players, neighbors, i, theta, b);
    players[i].total_payoff += Px;
    players[i].avg_payoff = players[i].total_payoff / players[i].age;
    int nc = 0;
    for (int j = 0; j < NEIGHBORS; j++) {
        if (players[neighbors[i][j]].strategy == 1) {
            nc++;
        }
    }
    double prob_coop = 1 / (1 + exp((2 - double(nc)) / K2));
    std::uniform_real_distribution<> dis(0.0, 1.0);
    double pro1 = dis(gen);

    if (pro1 <= prob_coop) {
        players[i].strategy = 1;
    }
    else {
        players[i].strategy = 0;
    }
}

// update the perception of comformists
void update_con_per_type(Player players[SIZE], int neighbors[SIZE][NEIGHBORS], int i, float theta, float b) {
    // 更新认知和角色
    int neighbor = neighbors[i][rand() % NEIGHBORS];
    if (players[neighbor].perception != players[i].perception || players[neighbor].type != players[i].type) {
        if (players[i].age != 0 && players[neighbor].age != 0) {
            double prob_update = 1 / (1 + exp((players[neighbor].avg_payoff - players[i].avg_payoff) / K));
            std::uniform_real_distribution<> dis(0.0, 1.0); // 定义范围
            double pro2 = dis(gen); // 生成随机小数
            if (pro2 <= prob_update) {
                players[neighbor].perception = players[i].perception;
                players[neighbor].type = players[i].type;
                players[neighbor].strategy = players[i].strategy;
                players[neighbor].age = 0;
                players[neighbor].total_payoff = 0;
                players[neighbor].avg_payoff = 0;
            }
        }
    }
}

// update the strategy of imitators
void update_pay_strategy(Player players[SIZE], int neighbors[SIZE][NEIGHBORS], int i, float theta, float b) {
    players[i].age += 1;
    double Px = update_payoff(players, neighbors, i, theta, b);
    players[i].total_payoff += Px;
    players[i].avg_payoff = players[i].total_payoff / players[i].age;

    int neighbor = neighbors[i][rand() % NEIGHBORS];
    if (players[i].strategy != players[neighbor].strategy) {
        double Py = update_payoff(players, neighbors, neighbor, theta, b);
        double prob_update = 1 / (1 + exp((Px - Py) / K1));
        std::uniform_real_distribution<> dis(0.0, 1.0); // 定义范围
        double pro1 = dis(gen); // 生成随机小数
        if (pro1 <= prob_update) {
            players[i].strategy = players[neighbor].strategy;
        }
    }
}

// update the perception of imitators
void update_pay_per_type(Player players[SIZE], int neighbors[SIZE][NEIGHBORS], int i, float theta, float b) {
    int neighbor = neighbors[i][rand() % NEIGHBORS];
    if (players[neighbor].perception != players[i].perception || players[neighbor].type != players[i].type) {
        if (players[i].age != 0 && players[neighbor].age != 0) {
            double prob_update = 1 / (1 + exp((players[neighbor].avg_payoff - players[i].avg_payoff) / K));
            std::uniform_real_distribution<> dis(0.0, 1.0); // 定义范围
            double pro2 = dis(gen); // 生成随机小数
            if (pro2 <= prob_update) {
                players[neighbor].perception = players[i].perception;
                players[neighbor].type = players[i].type;
                players[neighbor].strategy = players[i].strategy;
                players[neighbor].age = 0;
                players[neighbor].total_payoff = 0;
                players[neighbor].avg_payoff = 0;
            }
        }
    }
}

// Calculate the cooperation rate
float cooperation_rate(Player players[SIZE]) {
    int cooperator_count = 0;
    for (int i = 0; i < SIZE; i++) {
        if (players[i].strategy == 1) cooperator_count++;
    }
    return (float)cooperator_count / SIZE;
}

// MCS
float monte_carlo_simulation(Player players[SIZE], int neighbors[SIZE][NEIGHBORS], float v, float theta, float b) {
    init_strategy(players);
    init_game(players);
    init_type(players, v);
    init(players);

    float temp = 0;
    for (int step = 0; step < ITER; step++) {
        for (int t = 0; t < SIZE; t++) {
            int i = rand() % SIZE;
            if (players[i].type == 0)
                update_pay_strategy(players, neighbors, i, theta, b);
            else
                update_con_strategy(players, neighbors, i, theta, b);

            int j = rand() % SIZE;
            if (players[j].type == 0)
                update_pay_per_type(players, neighbors, j, theta, b);
            else
                update_con_per_type(players, neighbors, j, theta, b);
        }

        if (step >= (ITER - avg_ITER)) {
            float cr = cooperation_rate(players);
            if (cr == 0 || cr == 1) return cr;
            temp += cr;
        }
    }
    return temp / avg_ITER;
}

int main() {
    srand(time(NULL));
    Player players[SIZE];

    int neighbors[SIZE][NEIGHBORS];

    // 初始化邻居
    for (int i = 0; i < L; i++) {
        for (int j = 0; j < L; j++) {
            int index = i * L + j;
            neighbors[index][0] = ((i + 1) % L) * L + j;
            neighbors[index][1] = ((i - 1 + L) % L) * L + j;
            neighbors[index][2] = i * L + ((j + 1) % L);
            neighbors[index][3] = i * L + ((j - 1 + L) % L);
        }
    }

    float v = 0.5;
    float theta[1] = {0.5};
    float b[1] = { 1.5 };

    std::ofstream file("file name.csv", std::ios::out);
    file << "theta\\b";
    for (int j = 0; j < sizeof(b) / sizeof(b[0]); j++) {
        file << ",b=" << b[j];
    }
    file << "\n";

    for (int i = 0; i < sizeof(theta) / sizeof(theta[0]); i++) {
        file << "theta=" << std::fixed << std::setprecision(2) << theta[i];
        for (int j = 0; j < sizeof(b) / sizeof(b[0]); j++) {
            double total = 0.0;
            for (int k = 0; k < AVERAGE; k++) {
                float value = monte_carlo_simulation(players, neighbors, v, theta[i], b[j]);
                total += value;
            }
            double avg_value = total / AVERAGE;
            file << "," << std::setprecision(5) << avg_value;
        }

        file << "\n";
        file.flush();
    }

    file.close();
}


