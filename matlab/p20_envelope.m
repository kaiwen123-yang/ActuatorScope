function T = p20_envelope(work)
%P20_ENVELOPE Flags on simulated 200 ms candidate segments, not protection advice.
% The speed here is DRIVE-SIDE speed divided by the nominal ratio (rad/s
% expressed in rpm). It is not an independent measurement of the output.
names=["L0" "L1" "L2" "L3a" "L3b" "L4a" "L4b" "L4c"];
rows=cell(numel(names),1);
for j=1:numel(names)
    model=names(j);
    branch=cell(8,1);
    for block=1:8
        p=load(fullfile(work,"rk32",sprintf('%s_%04d.mat',model,(block-1)*32)), ...
            "key","cfg","branchStats","complete","prices");
        assert(p.complete && isequal(p.cfg,p20_config(model,32)))
        k=repmat(double(p.key(:,2:4)),7,1);
        index=repelem((0:6)',256);
        d=reshape(p.branchStats,[],17);
        tab=array2table([k,index,p.prices(:),d(:,4),d(:,3)*60/(2*pi),d(:,1), ...
            d(:,8)>0,d(:,9)>0,d(:,10)>0,d(:,4)>3,d(:,4)>9], ...
            'VariableNames',{'parent','history','drive','action','rms_mrad','peak_shaft_Nm', ...
            'peak_drive_equiv_rpm','peak_current_A','servo_clipped','iq_ref_clipped', ...
            'voltage_clipped','above_3Nm','above_9Nm'});
        if ~p.cfg.foc
            tab{:,["iq_ref_clipped","voltage_clipped"]}=NaN;
        end
        branch{block}=tab;
    end
    samples=vertcat(branch{:});
    assert(height(samples)==14336)
    file=fullfile(work,"annotation_"+model+".csv");
    writetable(samples,file)
    speed=samples.peak_drive_equiv_rpm;
    v=[height(samples),max(samples.peak_shaft_Nm),sum(samples.above_3Nm), ...
       sum(samples.above_9Nm),max(speed),sum(speed>233),sum(speed>320), ...
       sum(speed>490),sum(speed>640),sum(samples.servo_clipped), ...
       sum(samples.iq_ref_clipped),sum(samples.voltage_clipped)];
    rows{j}=[table(model),array2table(v,'VariableNames',{'branches','peak_Nm', ...
        'over3','over9','max_equiv_rpm','over233','over320','over490','over640', ...
        'servo_clipped','iq_ref_clipped','voltage_clipped'})];
end
T=vertcat(rows{:});
end
