// Viterbi relaxation: minimum over predecessors of cost[i] + row[rid[i]].
//
// uint64_t kotoha_relax_avx2(const int32_t *cost, const int32_t *rid,
//                            size_t n, const uint16_t *row)
// rdi = cost, rsi = rid, rdx = n, rcx = row
// Returns index << 32 | (uint32_t)minimum; the lowest index wins ties.
// Requires n >= 1 and one readable uint16_t past the last row element.

    .intel_syntax noprefix
#if defined(__ELF__)
#define NAME kotoha_relax_avx2
    .section .rodata
#elif defined(__APPLE__)
#define NAME _kotoha_relax_avx2
    .section __TEXT,__const
#else
#define NAME kotoha_relax_avx2
    .section .rdata,"dr"
#endif
    .p2align 5
.Lstep: .long 0, 1, 2, 3, 4, 5, 6, 7
.Lmask: .long 0xffff
.Leight: .long 8
.Lmax: .long 0x7fffffff

    .text
    .globl NAME
#ifdef __ELF__
    .type NAME, @function
#endif
    .p2align 4
NAME:
    .cfi_startproc
    xor     r8d, r8d
    mov     r9d, 0x7fffffff
    xor     r10d, r10d
    mov     r11, rdx
    and     r11, -8
    jz      .Ltail

    vpbroadcastd ymm0, [rip + .Lmax]
    vpxor   ymm1, ymm1, ymm1
    vmovdqa ymm2, [rip + .Lstep]
    vpbroadcastd ymm3, [rip + .Leight]
    vpbroadcastd ymm4, [rip + .Lmask]
    .p2align 4
.Lloop:
    vmovdqu ymm5, [rsi + r8*4]
    vpcmpeqd ymm6, ymm6, ymm6
    vpxor   ymm7, ymm7, ymm7
    vpgatherdd ymm7, [rcx + ymm5*2], ymm6
    vpand   ymm7, ymm7, ymm4
    vpaddd  ymm7, ymm7, [rdi + r8*4]
    vpcmpgtd ymm6, ymm0, ymm7
    vpminsd ymm0, ymm0, ymm7
    vpblendvb ymm1, ymm1, ymm2, ymm6
    vpaddd  ymm2, ymm2, ymm3
    add     r8, 8
    cmp     r8, r11
    jb      .Lloop

    // Reduce: broadcast the minimum, then take the smallest matching index.
    vextracti128 xmm5, ymm0, 1
    vpminsd xmm5, xmm5, xmm0
    vpshufd xmm6, xmm5, 0x4e
    vpminsd xmm5, xmm5, xmm6
    vpshufd xmm6, xmm5, 0xb1
    vpminsd xmm5, xmm5, xmm6
    vmovd   r9d, xmm5
    vpbroadcastd ymm5, xmm5
    vpcmpeqd ymm5, ymm5, ymm0
    vpbroadcastd ymm6, [rip + .Lmax]
    vpblendvb ymm1, ymm6, ymm1, ymm5
    vextracti128 xmm5, ymm1, 1
    vpminsd xmm5, xmm5, xmm1
    vpshufd xmm6, xmm5, 0x4e
    vpminsd xmm5, xmm5, xmm6
    vpshufd xmm6, xmm5, 0xb1
    vpminsd xmm5, xmm5, xmm6
    vmovd   r10d, xmm5
    vzeroupper

.Ltail:
    cmp     r8, rdx
    jae     .Ldone
.Lscalar:
    movsxd  rax, dword ptr [rsi + r8*4]
    movzx   eax, word ptr [rcx + rax*2]
    add     eax, [rdi + r8*4]
    cmp     eax, r9d
    jge     .Lnext
    mov     r9d, eax
    mov     r10d, r8d
.Lnext:
    inc     r8
    cmp     r8, rdx
    jb      .Lscalar
.Ldone:
    mov     eax, r9d
    shl     r10, 32
    or      rax, r10
    ret
    .cfi_endproc
#ifdef __ELF__
    .size NAME, .-NAME
    .section .note.GNU-stack, "", @progbits
#endif
