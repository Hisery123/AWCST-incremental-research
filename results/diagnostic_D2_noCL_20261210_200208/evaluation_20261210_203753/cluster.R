
library(mclust)
args <- commandArgs(trailingOnly=TRUE)
set.seed(42)
x <- as.matrix(read.csv(args[1], header=FALSE))
fit <- Mclust(x, G=7, modelNames="EEE", verbose=FALSE)
if (is.null(fit$classification)) {
    stop("mclust did not return classifications")
}
write.table(fit$classification, file=args[2],
            row.names=FALSE, col.names=FALSE)
