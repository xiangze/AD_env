# ============================================================================
# make/help.mk — make help の自動生成
#
#   ターゲットの行末に「## 説明」を書くと make help に載る。「##@ 見出し」で区切る。
#     ##@ 見出し
#     target: deps ## 説明
#   $(call help_cmd,<ターゲット名の正規表現>) で絞り込める(空なら全部)。
#   説明の無いターゲット(内部用)は載らない。
# ============================================================================
ifndef help_cmd
define help_cmd
awk -v filter='$(1)' ' \
  /^##@ / { sec = substr($$0, 5); next } \
  /^[a-zA-Z0-9][a-zA-Z0-9_.%-]*[ \t]*:.*## / { \
    t = $$0; sub(/[ \t]*:.*/, "", t); \
    d = $$0; sub(/^[^#]*## /, "", d); \
    if (filter != "" && t !~ filter) next; \
    if (sec != shown) { printf "\n%s\n", sec; shown = sec } \
    printf "  make %-28s %s\n", t, d \
  }' $(MAKEFILE_LIST)
endef
endif
