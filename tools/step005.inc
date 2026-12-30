if(!in_refinement && c.a.z.z<-.3){
    // Hold the pre-roof force assembly fixed. Re-evaluate the roof at the trial
    // end configuration and feed its wrench through the original constrained kick.
    const Car before=c;
    Car estimate=c;
    double saved[8][auditFields];
    auto save=[&](bool undo){
     for(int j=0;j<8;j++)for(int k=0;k<auditFields;k++){
      if(undo)wheelAudit[j][k]=saved[j][k];
      else saved[j][k]=wheelAudit[j][k];
     }
    };
    save(false);
    estimate.constrainedAdvance(dt,par,hub,normal,bounds,faces,n,ring);
    for(int round=1;round<=48;++round){
     save(true);
     Car trial=before;
     const double support=trial.roof_contact.ground(
      estimate.p,estimate.a,estimate.vel,estimate.w,nodes,trial.roof,dt,
      par[9],par[10],par[6],par[5],[&](V point,V load){trial.apply(point,load);});
     trial.constrainedAdvance(dt,par,hub,normal,bounds,faces,n,ring);
     const double dv=(trial.vel-estimate.vel).norm();
     const double spin=(trial.w-estimate.w).norm();
     error=max(dv,spin);
     iterations=round;
     if(!isfinite(error))throw 6;
     if(error<1.e-9 || round==48){
      c=trial;
      c.peak[1]=max(c.peak[1],support);
      duty[frame*6+n*3]+=(support>0.);
      duty[frame*6+n*3+1]+=support*dt;
      break;
     }
     estimate=trial;
    }
   }
