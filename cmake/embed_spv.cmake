# Converte um arquivo SPIR-V em um header C com um array de bytes.
# Uso: cmake -DIN=<arquivo.spv> -DOUT=<header.h> -P embed_spv.cmake
file(READ "${IN}" hex HEX)
string(LENGTH "${hex}" hexlen)
math(EXPR nbytes "${hexlen} / 2")
set(body "")
set(i 0)
set(col 0)
while(i LESS hexlen)
  string(SUBSTRING "${hex}" ${i} 2 byte)
  string(APPEND body "0x${byte},")
  math(EXPR i "${i} + 2")
  math(EXPR col "${col} + 1")
  if(col EQUAL 20)
    string(APPEND body "\n  ")
    set(col 0)
  endif()
endwhile()
file(WRITE "${OUT}"
"/* gerado automaticamente a partir de ${IN} — nao editar */
static const unsigned char gemm_spv[] = {
  ${body}
};
static const unsigned int gemm_spv_len = ${nbytes};
")
