# Plano para ultrapassar o 7 lugar da Rinha 2026

Objetivo: sair de "nao classificado" para top 5.
Baseline de referencia: rinha-de-backend-2026-zig (7 lugar).

---

## Status: o que ja esta implementado (Fases 1-8)

As fases 1 a 8 replicaram a arquitetura do competidor que ficou em 7 lugar:
- LB custom com fd-passing (src/lb.zig, src/fdpass.zig)
- Epoll single-thread com busy polling (src/server.zig)
- SIMD AVX2 inline asm vpmaddwd (src/vec.zig)
- Search confidence + seed + repair (src/knn.zig)
- JSON parser sequencial single-pass (src/json.zig)
- Warmup + mlockall + page touching
- Container tuning (cpuset, network_mode: none, FROM scratch)
- Preprocessor offline com k-means++ (src/preprocessor.zig)

**Resultado: empate tecnico com o 7 lugar. Codigo era praticamente identico.**

---

## Fase 9 - Otimizacoes que SUPERAM o competidor [IMPLEMENTADO]

Essas sao otimizacoes que o competidor NAO tem:

### 9.1 Cluster fast-path (knn.zig)
- [x] Se o cluster mais proximo e puro (100% legit ou 100% fraud) E a distancia ao centroide e pequena, retorna imediatamente sem repair
- [x] Elimina repair phase inteira pra ~70% das queries faceis
- **Impacto**: 2-5x speedup nas queries faceis (maioria do dataset)

### 9.2 Verdict-aware early exit (knn.zig)
- [x] Apos scan dos seed clusters, se o resultado ja e claro (<=1 fraud ou >=4 fraud) e nenhum cluster nao-escaneado poderia mudar o veredito, retorna sem repair
- [x] Verifica composicao de fraude dos clusters candidatos com bbox lower bound
- **Impacto**: elimina repair para queries "quase obvias" que o competidor ainda repararia

### 9.3 Tuning agressivo
- [x] seed=2 (mesmo que competidor, era 12 antes - fix critico)
- [x] CONFIDENT_DIST de 1400^2 -> 1200^2 (early exit mais agressivo)
- [x] UNANIMOUS_DIST = 2000^2 (threshold pra verdict-aware exit)
- [x] repair_block_budget de 4096 -> 2048 (menos trabalho desnecessario)
- **Impacto**: menos blocos escaneados por query, latencia p99 menor

### 9.4 Fast-path sem epoll (server.zig)
- [x] Quando o request chega completo no prefix do fd-pass, processa direto sem tocar no epoll
- [x] Economiza 3 syscalls por request: epoll_ctl_add + epoll_wait + epoll_ctl_del
- **Impacto**: para requests tipicos (<1KB), elimina overhead de event loop inteiro

### 9.5 SIMD header scanning (server.zig)
- [x] Busca por `\r\n\r\n` usando vetores de 32 bytes (@Vector(32, u8))
- [x] Fallback scalar pra headers pequenos
- **Impacto**: header parsing ~4x mais rapido para headers maiores

### 9.6 Fast float parser (json.zig)
- [x] Parser de float manual em vez de `std.fmt.parseFloat`
- [x] Sem lookup tables, sem handling de expoentes - so inteiro + fracao
- **Impacto**: ~3x mais rapido por campo numerico (6 campos por request)

---

## Fase 10 - Proximas otimizacoes (TODO)

### 10.1 io_uring com SQPOLL
- [ ] Substituir epoll por io_uring com SQPOLL mode
- [ ] Submission queue batching - multiplas operacoes por syscall
- [ ] Zero syscalls no hot path (kernel poll thread faz o trabalho)
- **Impacto estimado**: 20-50% throughput adicional

### 10.2 Quantizacao 8-bit nos blocos
- [ ] Reduzir vetores de i16 para i8 (metade da memoria)
- [ ] Usar `vpmaddubsw` (unsigned*signed byte multiply-add)
- [ ] Dobra do throughput SIMD (16 vetores por bloco em vez de 8)
- **Impacto estimado**: 2x throughput no scan de blocos
- **Risco**: precisa validar que accuracy nao cai

### 10.3 Cluster reordering por frequencia
- [ ] Durante warmup, contar quais clusters sao mais acessados
- [ ] Reordenar clusters no index pra hot clusters ficarem contiguos
- **Impacto estimado**: melhor cache locality, menos cache misses

### 10.4 Branch-free Top5
- [ ] Usar CMOV em vez de branch na insercao do Top5
- [ ] Eliminar branch mispredicts no hot loop
- **Impacto estimado**: ~10% no scan loop

---

## Resumo das diferencas vs competidor

| Otimizacao | Competidor | Nos |
|---|---|---|
| Cluster fast-path | Nao | Sim - skip inteiro pra clusters puros |
| Verdict-aware exit | Nao | Sim - exit sem repair quando veredito e claro |
| CONFIDENT_DIST | 1400^2 | 1200^2 (mais agressivo) |
| repair_block_budget | 4096 | 2048 (menos trabalho) |
| Fast-path sem epoll | Nao | Sim - 3 syscalls a menos por request |
| SIMD header scan | Nao | Sim - busca vetorial por \r\n\r\n |
| Fast float parser | std.fmt.parseFloat | Manual (3x mais rapido) |
| io_uring | Nao | Planejado |
| Quantizacao 8-bit | Nao | Planejado |
