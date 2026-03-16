#Attempt some Bland-Altman plots.
#Version 3 - same as 1, but only the full models (volume+shape), use different shapes to indicate
#sexes instead of different colors, and drop the involved dotted lines.
#Version 4 - same as 3, but only the first model, and change the heading.
#Version 5 - as of 10/27/16, there is data for just one model, only for adults.  Do 5 groups:
#4 by sex and race, and all combined.
#Version 6 - 02/24/17 data from 2 models.  The data is spread out vertically with a model indicator.
#Version 7 - make some specific changes as requested by Dr. Affuso.  In particular, some label differences, and
#for first plot, drop error bars, include a best fitting line, and display correlation value in upper left.
#Version 8 - partial answer to points brought up by reviewer.  We have a file that has BMI, DXA, ModB (uses BMI
#but no photographic data), ModBVS (uses volume and shape from photograph), and Formula (from paper by 
#Deurenberg P, Weststrate JA, Seidell JC. that uses age, sex, and BMI).
#The main difference is that we have to use the average on the x-axis, not just the reference.
#Version 9 - only the full model, but we have data from aim 2, and data from aim 1 that was trained with 
#the aim 2 data.
dat <- read.csv("Aim_12.csv",header=TRUE,as.is=TRUE)

#Set up subsets.  This data is not vertical, so we cannot run the plots in exactly the same way.
#Plots will be defined by indices to columns.  Columns are:
#1=IDs, 2=Age, 3=SEX, 4=BMI, 5=DXA, 6=ModB, 7=ModBVS, 8=Formula.
#Set up comparisons of DXA vs. the two models of interest, and the old formula..
#In this program, only 1 model.
ind1 <- 6
ind2 <- 7
#Root names for headings of plots.
root1 <- "DXA"
root2 <- "With Photo"
ncomp <- length(root2)
#Subsets.  We can do aim1 or aim2, also by sex and race.  Let's just do 1 and 2 for now.
nr <- length(dat[[1]])
ch1 <- dat$Aim==1
ch2 <- dat$Aim==2
chall <- rep(TRUE,nr)
chm <- dat$SEX==1
chc <- dat$Race==1
cha <- dat$Race==2
subs <- list(ch1,ch2,ch2&chm,ch2&(!chm),ch2&chc,ch2&cha,
ch2&chc&chm,ch2&chc&(!chm),
ch2&cha&chm,ch2&cha&(!chm),
chall)
subnames <- c("Aim 1 (Aim 2 Model)","Aim 2","Aim 2 Male","Aim 2 Female",
"Aim 2 Caucasian","Aim 2 African American",
"Aim 2 Caucasian Males","Aim 2 Caucasian Females",
"Aim 2 African American Males","Aim 2 African American Females",
"All")
nsub <- length(subnames)
#In this program, only model 2, and subset name will not be displayed.
mains <- c("","Bland-Altman Difference","Bland-Altman Ratio")
ylabs <- c("%s %% Body Fat","Body Fat Difference (%s-%s)","Body Fat Ratio ((%s-%s)/%s)")
xlabs <- c("","Mean","Mean")

pdf("Bland_Altman_Try9.pdf",onefile=TRUE,width=11,height=8.5)
###png("Bland_Altman_Try5_%d.png",units="in",width=11,height=8.5,res=200)
###tiff("Bland_Altman_Try7_%d.tiff",units="in",width=11,height=8.5,res=200)

for(curr in 1:ncomp)
{
	for(curm in 1:nsub)
	{
		cha <- subs[[curm]]
		ns <- sum(cha)
		#X is DEXA gold standard.
		X <- dat[[ind1[curr]]][cha]
		mmx <- range(X)
		Y <- dat[[ind2[curr]]][cha]
		Xm <- (X+Y)/2
		mmxm <- range(Xm)
		#Get differences and ratios.
		dif <- Y-X
		rat <- dif/X
		#For raw data, allow for limits of confidence interval.
		mm <- mean(Y)
		ss <- sd(Y)
		y1 <- c(Y,mm-2*ss,mm+2*ss)
		mmy <- range(y1)
		mm1 <- range(dif)
		mm2 <- range(rat)

		#Generate the headings for the plots.
		hd1 <- sprintf("%s vs. %s for %s",root2[curr],root1[curr],subnames[curm])
		hd2 <- sprintf("%s %s vs. %s for %s",mains[2],root2[curr],root1[curr],subnames[curm])
		hd3 <- sprintf("%s %s vs. %s for %s",mains[3],root2[curr],root1[curr],subnames[curm])
		yl1 <- sprintf(ylabs[1],root2[curr])
		yl2 <- sprintf(ylabs[2],root2[curr],root1[curr])
		yl3 <- sprintf(ylabs[2],root2[curr],root1[curr],root1[curr])
		
		
		#Do a raw scatterplot.
		plot(mmx,mmy,type="n",main=hd1,xlab=root1[curr],ylab=yl1)
		points(X,Y,pch=19)
		#Fit a line to the data.
		res <- lm(Y~X)
		abline(coef=res$coefficients,lwd=2)
		#Calculate and display correlation.
		cc <- cor(X,Y,use="complete.obs")
		ct <- sprintf("r=%6.4f",cc)
		text(mmx[1],mmy[2],labels=ct,adj=c(0,1))
		
		
		#B-A difference.
		plot(mmxm,mm1,type="n",main=hd2,xlab=xlabs[2],ylab=yl2)
		#Use the same marker type for both sexes instead of 15 for males.
		points(Xm,dif,pch=19)
		#Get overall mean and SD.
		mm <- mean(dif)
		ss <- sd(dif)
		#Get SE from SDs.
		se <- ss/ns
		#Plot the limits for each group.
		abline(h=mm-1.96*ss)
		abline(h=mm+1.96*ss)
		cat("Mean, SD, and CI for difference:\n")
		print(mm)
		print(ss)
		print(mm-1.96*ss)
		print(mm+1.96*ss)



		#Do the same analyses for the ratio plots.
		#In this program, do not plot raw data.
		#B-A difference.
		plot(mmxm,mm2,type="n",main=hd3,xlab=xlabs[3],ylab=yl3)
		points(Xm,rat,pch=19)
		#Get overall mean and SD.
		mm <- mean(rat)
		ss <- sd(rat)
		#Get SE from SDs.
		se <- ss/ns
		#Plot the limits for each group.
		abline(h=mm-1.96*ss)
		abline(h=mm+1.96*ss)
		cat("Mean, SD, and CI for ratio:\n")
		print(mm)
		print(ss)
		print(mm-1.96*ss)
		print(mm+1.96*ss)
	}
}

dev.off()

