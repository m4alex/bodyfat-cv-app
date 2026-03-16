#Implement the test of correlations as in Meng et al.
#Same as version 1 for new data.  Note that we have 2 models.  I just repeated the
#BMI and DXA information, and put a model indicator in
#Version 3 - for the SixPreds data.  This includes models with no photographic information.
#In this version, we will not only compare the model with BMI, but run comparisons among several
#pairs of models.
#Version 4 - also calculate Lin's concordance coefficient.
dat <- read.csv("SixPreds.csv",header=TRUE,as.is=TRUE)
#Set some subsetting vectors.
nr <- length(dat[[1]])
chc <- dat$ID<4000
cha <- rep(TRUE,nr)
subs <- list(chc,!chc,cha)
subnames <- c("Children","Adults","All")
#Set up indices to pairs of models to compare.
indsl <- list(c(4,7),c(4,8),c(4,9),c(4,10),c(4,11),c(4,12),
c(7,8),c(7,9),c(8,9),c(10,11),c(10,12),c(11,12))


allgrp <- NULL
allr1 <- NULL
allr2 <- NULL
allr12 <- NULL
alln <- NULL
allZ <- NULL
allP <- NULL
allcc12 <- NULL
allcc1d <- NULL
allcc2d <- NULL

#Loop through all outcome columns.
for(curi in 1:length(indsl))
{
	#Pick up the current indices.
	inds <- indsl[[curi]]
	for(curg in 1:length(subnames))
	{
		#Pick up the choose vector.
		ch <- subs[[curg]]
		#Generate a full name for the comparison.
		hd <- sprintf("%s vs. %s for %s",names(dat)[inds[1]],names(dat)[inds[2]],subnames[curg])
		allgrp <- c(allgrp,hd)
		#Get the raw data: first prediction, second prediction, DXA.
		pr1 <- dat[[inds[1]]][ch]
		pr2 <- dat[[inds[2]]][ch]
		dxa <- dat$DXA[ch]
		#Get the three correlations.
		r1 <- cor(pr1,dxa)
		r2 <- cor(pr2,dxa)
		r12 <- cor(pr1,pr2)
		allr1 <- c(allr1,r1)
		allr2 <- c(allr2,r2)
		allr12 <- c(allr12,r12)
		#Make the Fisher transform of the first two.
		z1 <- log((1+r1)/(1-r1))
		z2 <- log((1+r2)/(1-r2))
		#Get the average of the squares of the first two correlations.
		rb <- (r1^2+r2^2)/2
		#Calculate the term named f in the paper.
		f <- (1-r12)/(2*(1-rb))
		#Use this to calculate the term named h in the paper.
		h <- (1-f*rb)/(1-rb)
		#Get n, then calculate the z-score.
		n <- sum(ch)
		alln <- c(alln,n)
		z <- (z2-z1)*sqrt((n-3)/(2*(1-r12)*h))
		#Assuming z2 is greater than z1, get the one-tailed p-value.
		p <- pnorm(z,lower.tail=FALSE)
		allZ <- c(allZ,z)
		allP <- c(allP,p)
		#For the concordance coefficients, we need the variances of all three.
		v1 <- var(pr1)
		v2 <- var(pr2)
		vd <- var(dxa)
		#Also get the appropriate covariances.
		c12 <- cov(pr1,pr2)
		c1d <- cov(pr1,dxa)
		c2d <- cov(pr2,dxa)
		#Get the three averages, and make the appropriate squared differences.
		av1 <- mean(pr1)
		av2 <- mean(pr2)
		avd <- mean(dxa)
		ds12 <- (av1-av2)^2
		ds1d <- (av1-avd)^2
		ds2d <- (av2-avd)^2
		#Finally, get the coeffiences.
		cc12 <- 2*c12/(v1+v2+ds12)
		cc1d <- 2*c1d/(v1+vd+ds1d)
		cc2d <- 2*c2d/(v2+vd+ds2d)
		allcc12 <- c(allcc12,cc12)
		allcc1d <- c(allcc1d,cc1d)
		allcc2d <- c(allcc2d,cc2d)
	}
}

allout <- data.frame(Group=allgrp,R_BD=allr1,R_MD=allr2,R12=allr12,
N=alln,Z=allZ,P=allP,LinCC12=allcc12,LinCC1D=allcc1d,LinCC2D=allcc2d)
write.csv(allout,"CorTestOut4.csv",row.names=FALSE,quote=FALSE)
