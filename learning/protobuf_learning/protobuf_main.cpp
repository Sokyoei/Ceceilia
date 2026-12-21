#include <string>

#include <fmt/core.h>

#include "learning/protobuf_learning/protobuf_v2.pb.h"  // 适配 bazel 构建结构

int main(int argc, char const* argv[]) {
    GOOGLE_PROTOBUF_VERIFY_VERSION;

    Ahri::Person person;
    person.set_id(1);
    person.set_name("Ahri");

    std::string str;
    person.SerializeToString(&str);
    fmt::println("{}", str);

    google::protobuf::ShutdownProtobufLibrary();
    return 0;
}
