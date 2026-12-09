#include <cstdlib>

// Define global vảiables in cec22_test_func.cpp.
double *OShift = nullptr;
double *M = nullptr;
double *y = nullptr;
double *z = nullptr;
double *x_bound = nullptr;

int ini_flag = 0;
int n_flag = 0;
int func_flag = 0;
int *SS = nullptr;

// Source function in CEC2022 source.
extern void cec22_test_func(
    double *x,
    double *f,
    int nx,
    int mx,
    int func_num
);

// API for Python ctypes.
extern "C" int cec22_evaluate(
    double *X,
    double *F,
    int D,
    int N,
    int func_num
) {
    if (X == nullptr || F == nullptr) {
        return 1;
    }

    if (D != 10 && D != 20) {
        return 2;
    }

    if (N <= 0) {
        return 3;
    }

    if (func_num < 1 || func_num > 12) {
        return 4;
    }

    cec22_test_func(X, F, D, N, func_num);

    return 0;
}