# ==============================================================================
# B6 模型分析脚本
# 贝叶斯Beta GLMM，随机截距+Stage随机斜率，Color为分类变量
# 因变量: FrontProp (0~1 概率值)
# ==============================================================================

sink("LME_B6/analysis_output_B6.txt", split = TRUE)

# ==============================================================================
# 0. 安装和加载必要的包
# ==============================================================================

required_packages <- c(
  "brms", "tidybayes", "bayestestR",
  "emmeans", "readxl", "dplyr", "tidyr"
)

for (pkg in required_packages) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
    install.packages(pkg, quiet = TRUE)
    library(pkg, character.only = TRUE)
  }
}

# ==============================================================================
# 1. 数据读取与预处理
# ==============================================================================

cat("\n======== 数据读取与预处理 ========\n")

lme_data <- read_excel("LME/lme_data_merged.xlsx")

lme_data <- lme_data %>%
  mutate(
    Group     = factor(Group,  levels = 1:3, labels = c("noevi", "ctrl", "evi")),
    Stage     = factor(Stage,  levels = 1:3, labels = c("truth", "deception", "post")),
    Color     = factor(Color,  levels = 1:5, labels = c("white_10", "green_30", "purple_50", "red_70", "yellow_90")),
    Subject   = factor(Subject),
    SubjectID = factor(SubjectID),
    gender    = factor(gender),
    age_c     = scale(age, scale = FALSE)[, 1]
  )

# ---- Beta回归的边界值处理 ----
# 使用 Smithson & Verkuilen (2006) 变换: y' = (y*(n-1)+0.5)/n
n_obs <- nrow(lme_data)
lme_data <- lme_data %>%
  mutate(FrontProp_beta = (FrontProp * (n_obs - 1) + 0.5) / n_obs)

boundary_count <- sum(lme_data$FrontProp == 0 | lme_data$FrontProp == 1, na.rm = TRUE)
cat(sprintf("FrontProp 边界值数量（0或1）: %d\n", boundary_count))
cat("已使用 Smithson & Verkuilen (2006) 变换处理边界值\n")

options(contrasts = c("contr.sum", "contr.poly"))

# ==============================================================================
# 辅助函数
# ==============================================================================

save_bayes_summary <- function(model, prefix) {
  if (is.null(model)) return(NULL)
  fe <- as.data.frame(fixef(model, summary = TRUE))
  write.csv(fe, sprintf("LME_B6/%s_fixef.csv", prefix), row.names = TRUE)
  re <- as.data.frame(VarCorr(model))
  write.csv(re, sprintf("LME_B6/%s_ranef.csv", prefix), row.names = FALSE)
  loo_result <- tryCatch(loo(model), error = function(e) NULL)
  if (!is.null(loo_result)) {
    saveRDS(loo_result, sprintf("LME_B6/%s_loo.rds", prefix))
    cat(sprintf("  LOO-CV 已保存: %s_loo.rds\n", prefix))
  }
}

bayes_simple_effects_color_factor <- function(model, model_name, prefix) {
  cat(sprintf("\n--- 贝叶斯简单效应分析: ~ Stage | Group * Color [%s] ---\n", model_name))
  emm <- tryCatch(
    emmeans(model, ~ Stage | Group * Color),
    error = function(e) { cat(sprintf("  emmeans 失败: %s\n", e$message)); NULL }
  )
  if (is.null(emm)) return(NULL)
  se <- contrast(emm, method = "pairwise")
  se_df <- as.data.frame(summary(se))
  print(summary(se))
  write.csv(se_df, sprintf("LME_B6/%s_simple_effects_stage.csv", prefix), row.names = FALSE)
  cat(sprintf("  已保存: %s_simple_effects_stage.csv\n", prefix))
  return(invisible(se_df))
}

# ==============================================================================
# 2. 模型拟合：B6
# ==============================================================================

BAYES_ITER   <- 2000
BAYES_WARMUP <- 1000
BAYES_CHAINS <- 4
BAYES_CORES  <- min(4, parallel::detectCores() - 1)
BAYES_SEED   <- 42

fixed_color_factor <- "FrontProp ~ Group * Stage * Color + age_c + gender"

cat("\n--- B6: 贝叶斯Beta GLMM，随机截距+Stage随机斜率，Color分类 ---\n")
mB6 <- tryCatch(
  brm(as.formula(paste("FrontProp_beta ~",
                        sub("^FrontProp ~ ", "", fixed_color_factor),
                        "+ (1 + Stage | Subject)")),
      data    = lme_data,
      family  = Beta(link = "logit"),
      iter    = BAYES_ITER, warmup = BAYES_WARMUP,
      chains  = BAYES_CHAINS, cores = BAYES_CORES,
      seed    = BAYES_SEED,
      silent  = 2,
      file    = "LME_B6/B6_fit"),
  error = function(e) { cat("B6 失败:", e$message, "\n"); NULL }
)

if (!is.null(mB6)) {
  cat("B6 拟合完成\n")
  print(summary(mB6))
  save_bayes_summary(mB6, "B6")
  bayes_simple_effects_color_factor(mB6, "B6", "B6")
}

sink()
cat("\n分析完成！结果已保存至 LME_B6/ 文件夹\n")