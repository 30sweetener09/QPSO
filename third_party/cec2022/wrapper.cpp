// Wrapper xuất hàm CEC2022 chính thức ra DLL để gọi từ Python (ctypes); chỉ để đối chiếu.
// File cec22_test_func.cpp và thư mục input_data/ là bản gốc của ban tổ chức
// (github.com/P-N-Suganthan/2022-SO-BO). evobench/build_native.py tạo bản sao
// cec22_patched.cpp, chỉ đổi đường dẫn "input_data/" thành thư mục do Python truyền vào
// qua set_data_dir().
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

char cec_data_dir[1024] = "input_data";

#include "cec22_patched.cpp"

// Biến toàn cục mà code gốc khai báo extern (bản gốc định nghĩa chúng trong file main).
double *OShift = NULL, *M = NULL, *y = NULL, *z = NULL, *x_bound = NULL;
int ini_flag = 0, n_flag, func_flag, *SS = NULL;

extern "C" {

EXPORT void set_data_dir(const char *path) {
    strncpy(cec_data_dir, path, sizeof(cec_data_dir) - 1);
    cec_data_dir[sizeof(cec_data_dir) - 1] = '\0';
    ini_flag = 0;  // nạp lại dữ liệu ở lần gọi sau
}

// x: mx điểm liên tiếp, mỗi điểm nx số thực (mảng C-order shape (mx, nx)); f: mx kết quả.
EXPORT void cec22_eval(double *x, double *f, int nx, int mx, int func_num) {
    cec22_test_func(x, f, nx, mx, func_num);
}

}
