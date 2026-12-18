// Exercise the session factory without initializing an NPU or connecting to peers.
#include "runtime/megamoe_session.hpp"
#include "host_device/shmem_common_types.h"

#include <cassert>
#include <stdexcept>

namespace deepep {
static SessionOptions captured;

Session::Session(int, int, uint64_t, const std::string&, unsigned, const SessionOptions& options,
                 const std::vector<uint8_t>&)
{
    captured = options;
}
}  // namespace deepep

int main(int argc, char** argv)
{
    using namespace deepep;
    assert(argc == 2);
    const bool elastic = std::string(argv[1]) == "elastic";
    const auto create = [](const char* backend) {
        megamoe::create_runtime(0, 64, 160ULL << 20, "unused", 120, false, backend);
        return captured;
    };
    const auto mte = create("mte");
    assert(!mte.udma && !mte.dedicated_peer_qp);

    const auto urma = create("urma");
    assert(urma.udma && urma.dedicated_peer_qp == !elastic);
    assert(urma.required_peer_transports == (ACLSHMEM_TRANSPORT_MTE | ACLSHMEM_TRANSPORT_UDMA));

    try {
        const auto hybrid = create("hybrid");
        assert(!elastic);
        assert(hybrid.megamoe && hybrid.udma && hybrid.dedicated_peer_qp);
        assert(hybrid.maximum_bytes == mte.maximum_bytes);
        // An MTE-only peer is eligible for the hybrid fallback, but never for URMA.
        assert(hybrid.required_peer_transports == ACLSHMEM_TRANSPORT_MTE);
    } catch (const std::invalid_argument&) {
        assert(elastic);
    }
}
