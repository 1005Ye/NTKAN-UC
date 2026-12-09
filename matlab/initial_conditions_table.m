function rows = initial_conditions_table(c,day)
% Serialize the exact pre-horizon boundary, in hours and MW.
Day=repmat(day,c.G,1); Generator=(1:c.G)';
initial_status=c.u0; initial_power=c.p0;
initial_up_time=c.minup; initial_down_time=c.mindown;
initial_up_time(c.u0==1)=c.duration0(c.u0==1);
initial_down_time(c.u0==0)=c.duration0(c.u0==0);
rows=table(Day,Generator,initial_status,initial_power,initial_up_time,initial_down_time);
end
