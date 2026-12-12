#pragma once

#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cssrlib::test {

struct TestFailure : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        registry().push_back({name, std::move(fn)});
    }
};

inline int run_all() {
    int passed = 0;
    int failed = 0;
    for (const auto& tc : registry()) {
        try {
            tc.fn();
            ++passed;
            std::cout << "[  OK  ] " << tc.name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cerr << "[ FAIL ] " << tc.name << ": " << e.what() << "\n";
        } catch (...) {
            ++failed;
            std::cerr << "[ FAIL ] " << tc.name << ": unknown exception\n";
        }
    }
    std::cout << "Summary: " << passed << " passed, " << failed << " failed.\n";
    return failed == 0 ? 0 : 1;
}

}  // namespace cssrlib::test

#define TEST(name)                                                           \
    static void test_##name();                                               \
    static ::cssrlib::test::Registrar reg_##name(#name, test_##name);        \
    static void test_##name()

#define EXPECT_TRUE(cond)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::ostringstream _oss;                                         \
            _oss << __FILE__ << ":" << __LINE__ << " EXPECT_TRUE(" #cond     \
                 << ") failed";                                              \
            throw ::cssrlib::test::TestFailure(_oss.str());                  \
        }                                                                    \
    } while (0)

#define EXPECT_FALSE(cond) EXPECT_TRUE(!(cond))

#define EXPECT_EQ(a, b)                                                      \
    do {                                                                     \
        const auto _va = (a);                                                \
        const auto _vb = (b);                                                \
        if (!(_va == _vb)) {                                                 \
            std::ostringstream _oss;                                         \
            _oss << __FILE__ << ":" << __LINE__ << " EXPECT_EQ(" #a ", " #b  \
                 << ") failed: " << _va << " != " << _vb;                    \
            throw ::cssrlib::test::TestFailure(_oss.str());                  \
        }                                                                    \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                               \
    do {                                                                     \
        const double _va = static_cast<double>(a);                           \
        const double _vb = static_cast<double>(b);                           \
        const double _dt = std::abs(_va - _vb);                              \
        if (std::isnan(_dt) || _dt > (tol)) {                                \
            std::ostringstream _oss;                                         \
            _oss << __FILE__ << ":" << __LINE__ << " EXPECT_NEAR(" #a ", "   \
                 << #b << ", " << (tol) << ") failed: " << _va << " vs "     \
                 << _vb << " (diff=" << _dt << ")";                          \
            throw ::cssrlib::test::TestFailure(_oss.str());                  \
        }                                                                    \
    } while (0)

#define EXPECT_THROW(expr, ExType)                                           \
    do {                                                                     \
        bool _caught = false;                                                \
        try {                                                                \
            (void)(expr);                                                    \
        } catch (const ExType&) {                                            \
            _caught = true;                                                  \
        }                                                                    \
        if (!_caught) {                                                      \
            std::ostringstream _oss;                                         \
            _oss << __FILE__ << ":" << __LINE__                              \
                 << " EXPECT_THROW(" #expr ", " #ExType ") did not throw";   \
            throw ::cssrlib::test::TestFailure(_oss.str());                  \
        }                                                                    \
    } while (0)

#define CSSRLIB_TEST_MAIN() \
    int main() { return ::cssrlib::test::run_all(); }
