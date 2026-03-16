************************************************;
*       SAS Code for Table 1                   *;
************************************************;

libname pb1 "c:\users\othomas\dropbox\photobody\primary paper";


Proc means data=pb1.dataforicpsr;
where age>18;
var age bmi dxabf height weight;
run;

Proc means data=pb1.dataforicpsr;
where age<19;
var age bmi  bmipct dxabf height weight;
run;

Proc freq data=pb1.dataforicpsr;
where age>18;
table race gender;
run;

Proc freq data=pb1.dataforicpsr;
where age<19;
table race gender;
run;
