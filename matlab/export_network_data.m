function export_network_data(system,data_dir,output_file,options)
% Export the actual case matrices; Python can read using scipy.io.loadmat.
if nargin<4, options=struct(); end
o=uc_options(options); c=load_uc_case(system,data_dir,o);
PTDF=c.H; generator_incidence=c.C; line_limits=c.limit; load_rate=c.rate;
generator_bus_row=full(c.C'*(1:c.B)');
line_ids=c.line_ids; bus_ids=c.bus_ids;
Pmin=c.pmin; Pmax=c.pmax; RampUp=c.ru; RampDown=c.rd;
StartRamp=c.su; ShutRamp=c.sd; min_up=c.minup; min_down=c.mindown;
initial_status=c.u0; initial_power=c.p0; initial_duration=c.duration0;
reserve_margin=o.reserve_margin; max_switches=o.max_switches;
save(output_file,'PTDF','generator_incidence','line_limits','load_rate', ...
    'generator_bus_row','line_ids','bus_ids','Pmin','Pmax','RampUp','RampDown', ...
    'StartRamp','ShutRamp','min_up','min_down','initial_status','initial_power', ...
    'initial_duration','reserve_margin','max_switches','-v7');
end
