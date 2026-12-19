// Run the device sender with recording MTE and SHMEM calls. No visibility,
// completion ordering or timing is simulated by this test.
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>

#define __aicore__
#define __ubuf__
#define __gm__
#define DEEPEP_OPTIMIZED_MEGA_MOE_GMM2_COMBINE_H

using bfloat16_t = uint16_t;
constexpr uint32_t META_INFO_SIZE = 8, RANK_ID = 0, WAVE_COMBINE_META_INFO_TOKEN_CAPACITY = 384;
constexpr uint32_t bytes = 5120 * sizeof(bfloat16_t);
struct Plan {
    uint32_t peerPutMode = 1, epWorldSize = 64, aicNum = 32, blockAivNum = 64, h = 5120, hiddenDim = 4608;
    uint32_t topK = 6, sharedExpertNum = 1, moeExpertPerRank = 6, variableTokenCounts = 0, bs = 1024;
};

struct Params {
    struct { int32_t* metaInfoPtr; uint8_t* gmm2MmadResPtr; } workspaceInfo;
    struct { uint8_t* combineSendPtr; } peermemInfo;
};
template <class T> struct LocalTensor {
    T* data;
    T GetValue(uint32_t i) const { return data[i]; }
    T* GetPhyAddr() { return data; }
};
struct WaveCombineScratch { LocalTensor<int32_t> metaInfoTensor; };
struct WaveCombineBufferConfig {};
struct MoeStageCommonConfig {};
int32_t ReadGmByPassDCache(int32_t* ptr) { return *ptr; }
namespace CombineImpl {
uint32_t LoadGmCombineTokenRoute(const Params& p, uint32_t row) { return p.workspaceInfo.metaInfoPtr[row * 8 + 1]; }
uint32_t GetCombineDstRowIndex(uint32_t flat, const Params&) { return flat; }
}

enum { PIPE_S, PIPE_MTE3, ACLSHMEMX_UDMA_ODR_RO, ACLSHMEM_TRANSPORT_UDMA };
struct State { uint32_t topo_list[64]; } state;
struct Info { uint32_t qp_num = 1; } info;
struct Queue { uint32_t state_addr = 1, buf_addr = 1, depth = 1024, wqe_size = 64; };
std::array<Queue, 64> queues;
auto* aclshmemi_get_state() { return &state; }
auto* aclshmemi_udma_qp_info_fetch() { return &info; }
uint32_t aclshmemi_udma_compute_slot(uint32_t peer, uint32_t) { return peer; }
auto* aclshmemi_udma_get_qp_ctx(Info*, uint32_t slot, uint32_t qp)
{
    assert(qp == 0);
    return &queues.at(slot);
}
struct aclshmemx_udma_op_config_t { uint32_t submit, a, b, order; };
struct aclshmemx_submit_state_t {};
struct aclshmemx_submit_t { explicit aclshmemx_submit_t(aclshmemx_submit_state_t&) {} };
struct aclshmemx_defer_t { explicit aclshmemx_defer_t(aclshmemx_submit_state_t&) {} };

constexpr uint32_t nRows = 640;
std::vector<uint8_t> data(nRows * bytes);
std::array<uint32_t, nRows> owners{}, writes{};
std::array<uint32_t, 64> quiet{}, pending{};
uint32_t job, localRows, remoteRows;
template <typename T, int pipe, const aclshmemx_udma_op_config_t& config, class... Submit>
void aclshmemx_udma_qp_put_nbi(T* dst, T* src, uint8_t* ub, uint32_t len, uint32_t peer, uint32_t qp,
                               uint32_t, Submit...)
{
    const auto row = (src - data.data()) / bytes;
    assert(src == data.data() + row * bytes && len == bytes && qp == 0);
    assert(dst == data.data() + (nRows - 1 - row) * bytes);
    assert(owners.at(row) == peer && peer % 32 == job);
    assert((pipe == PIPE_S) == (ub == nullptr));
    assert(++pending.at(peer) <= 16);
    if (config.submit) pending[peer] = 0;
    ++writes.at(row);
    ++remoteRows;
}
void aclshmemx_udma_qp_quiet(uint32_t peer, uint32_t qp)
{
    assert(qp == 0 && peer % 32 == job && pending.at(peer) == 0);
    ++quiet.at(peer);
}
void CombineWaveTokenRange(const MoeStageCommonConfig&, const WaveCombineBufferConfig&, WaveCombineScratch&,
                           const Params&, uint8_t* base, uint32_t first, uint32_t count, uint64_t meta, uint32_t& seq)
{
    assert(base == data.data() && meta == first);
    for (uint32_t row = first; row < first + count; ++row) {
        assert(owners.at(row) % 32 == job);
        ++writes.at(row);
    }
    seq += count;
    localRows += count;
}
namespace OptimizedAscendTimer { enum { AIV_COMBINE, AIV_COMBINE_ISSUE, AIV_COMBINE_WAIT }; }
struct OptimizedAscendTimerDevice {
    uint32_t mte = 0, udma = 0;
    bool Enabled() { return true; }
    void StartSpan(int) {}
    void EndSpan(int) {}
};
struct OptimizedAscendTimerWaitScope { OptimizedAscendTimerWaitScope(OptimizedAscendTimerDevice*, int) {} };
void WaitUntilGmFlagAtLeast(int32_t* ready, int32_t required) { assert(*ready >= required); }
struct OptimizedAscendTimerTileScope {
    OptimizedAscendTimerTileScope(OptimizedAscendTimerDevice* t, int type, uint32_t, uint32_t n, uint32_t rows)
    {
        assert(n == UINT32_MAX);
        (type == OptimizedAscendTimer::AIV_COMBINE_ISSUE ? t->udma : t->mte) += rows;
    }
};

#include "kernels/mega_moe/quantized/stage/mega_moe_peer_combine.hpp"
using namespace MegaMoeOptimizedImpl;

void TestSender(uint32_t rank, bool dedicated)
{
    localRows = remoteRows = 0;
    writes.fill(0);
    quiet.fill(0);
    info.qp_num = dedicated ? 1 : 32;
    std::array<int32_t, 128> prefix{};
    std::array<int32_t, nRows * 8> meta{};
    std::array<int32_t, 256> descriptors{};
    Params p{{meta.data(), data.data()}, {data.data()}};
    WaveCombineScratch scratch{{descriptors.data()}};
    OptimizedAscendTimerDevice timer;
    uint32_t rows = 0, expectedRemote = 0;
    // Expert zero is empty. The second has zeros, short sends, full batches,
    // partial batches and a split peer at a 256-row boundary.
    constexpr uint32_t sizes[]{0, 1, 3, 4, 15, 16, 17, 23};
    for (uint32_t peer = 0; peer < 64; ++peer) {
        state.topo_list[peer] = peer == 5 ? 0 : ACLSHMEM_TRANSPORT_UDMA;
        queues[peer].state_addr = peer == 39 ? 0 : 1;
        for (uint32_t i = 0; i < sizes[peer % 8]; ++i, ++rows) {
            owners.at(rows) = peer;
            const uint32_t flat = nRows - 1 - rows;
            meta.at(rows * 8) = (i % 2) ? peer : (0x80000000U | (peer << 16) | flat);
            meta.at(rows * 8 + 1) = flat;
        }
        prefix[64 + peer] = rows;
    }
    for (job = 0; job < 32; ++job) {
        const auto mask = FlashPeerQueueMask(rank, 8, job);
        uint32_t posted = 0, seq = 0;
        for (uint32_t start = 0; start < rows; start += 256) {
            posted |= SendFlashPeerSlice({}, p, {prefix.data()}, job, mask, 1, start,
                                         rows - start > 256 ? 256 : rows - start, {}, scratch, seq, timer);
        }
        QuietFlashPeerQueues(job, posted, timer);
    }
    for (uint32_t peer = 0; peer < 64; ++peer) {
        const bool remote = ACLSHMEM_UDMA_SUPPORTED && dedicated && peer / 8 != rank / 8 && peer != 5 && peer != 39;
        if (remote) expectedRemote += sizes[peer % 8];
        assert(quiet.at(peer) == (remote && sizes[peer % 8] != 0));
        assert(pending.at(peer) == 0);
    }
    for (uint32_t i = 0; i < rows; ++i) assert(writes[i] == 1);
    assert(localRows + remoteRows == rows && remoteRows == expectedRemote);
    assert(timer.udma == remoteRows && timer.mte == localRows);
}

int main()
{
    for (uint32_t shared : {0U, 1U}) {
        for (uint32_t experts : {6U, 7U}) {
            Plan p;
            p.sharedExpertNum = shared;
            p.moeExpertPerRank = experts;
            for (uint32_t bs : {0U, 1U, 256U, 257U, 1024U, 1025U}) {
                p.bs = bs;
                assert(UseFlashPeerRows(p, 32) == (bs > 0 && bs <= 1024));
                assert(!UseFlashPeerRows(p, 24));
            }
            p.bs = 32;
            p.peerPutMode = 0;
            assert(!UseFlashPeerRows(p, 32));
            p.peerPutMode = 1;
            p.variableTokenCounts = 1;
            assert(!UseFlashPeerRows(p, 32));
        }
    }
    for (uint32_t rank = 0; rank < 64; ++rank) {
        for (uint32_t peer = 0; peer < 64; ++peer) {
            assert(UseLocalCombine(rank, peer, 0) == (peer == rank));
            assert(UseLocalCombine(rank, peer, 8) == (peer / 8 == rank / 8));
        }
        TestSender(rank, true);
        TestSender(rank, false);
    }
}
