"""Independent coupon finish surface and stock condition measurements."""
import numpy as np
from scipy.ndimage import label

from . import orientation_marks as marks
from .colour import luminance_from_frame,rgb_lab
from .cover import share,summaries
from .spatial import read_polygon
from .coupon_meter import box_for,box_members,checked_box,same_grid
from .values import InputError,integer,rounded,value_range


def limit(options):
    return value_range(options.get("finish_light_floor",.48),"Bright coupon finish light",0.,1.)


def dark_limit(options):
    return value_range(options.get("dark_floor",.23),"Original upper dark mark light",0.,1.)


def patch_summary(lux,valid,scope,cutoff):
    values=lux[scope&valid]
    if len(values):
        q10,q50,q90=np.percentile(values,[10,50,90])
        typical,spread=rounded(q50,7),rounded(q90-q10,7)
    else:
        typical=spread=None
    return {"stock_pixels":int(scope.sum()),"observed_pixels":len(values),
            "original_coverage":share(len(values),scope.sum()),"bright_sites":int((values>=cutoff).sum()),
            "typical_light":typical,"central_light_span":spread}


def stock_patch(frame,options,bounds,title,save=False):
    scope,outline=box_members(frame.shape,bounds)
    lux,valid=luminance_from_frame(frame)
    measured=scope&valid
    cutoff=limit(options)
    report={"title":title,"annotation":outline,"statistics":patch_summary(lux,valid,scope,cutoff),
            "legend":"Reads actual reflected light from a marked area of coupon finish."}
    if save:
        report["guidance"]={"bounds_xyxy":bounds,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                            "scale_mm":frame.metadata.mm_per_pixel,"finish_light_floor":cutoff}
    return report,{"main":np.where(measured,lux,np.nan),"support":measured,
                   "selection":measured&(lux>=cutoff),"uncertain":scope&~valid}


def finish_ledger(frame,options):
    report,arrays=stock_patch(frame,options,box_for(frame,options),"Coupon finish ledger",True)
    _attach_orientation_ledger(frame,options,report,arrays)
    return report,arrays


def finish_repeat(frame,options):
    guide=options.get("finish_finding")
    if guide is None:
        report,arrays=stock_patch(frame,options,box_for(frame,options),"Coupon finish repeat")
        return report,arrays
    if guide.get("grid")!=list(frame.shape) or guide.get("orientation")!=frame.metadata.orientation:
        raise InputError("Measure the same original coupon finish grid.")
    bounds=checked_box(frame,guide.get("bounds_xyxy"))
    report,arrays=stock_patch(frame,guide,bounds,"Coupon finish repeat")
    if guide.get("orientation_marks"):
        _attach_orientation_repeat(frame,guide,report,arrays,bounds)
    return report,arrays


def _site_pixel_rows(frame,bounds):
    positions=marks.eight_site_positions(bounds)
    return marks.site_pixels(positions,frame.shape)


def _site_readings(frame,light,bounds,cutoff):
    pixels=_site_pixel_rows(frame,bounds)
    return [
        marks.read_site(frame,light,index,col,row,cutoff)
        for index,(col,row) in enumerate(pixels)
    ]


def _mark_planes(frame,site_rows):
    """Boolean planes for the eight fixed reading sites.

    Only physically observed pixels enter ``support``/``selection``; a site the
    independent photo did not capture stays unsupported and is flagged uncertain.
    """
    observed=np.zeros(frame.shape,dtype=bool)
    dark=np.zeros(frame.shape,dtype=bool)
    unsupported=np.zeros(frame.shape,dtype=bool)
    for row in site_rows:
        y,x=row["y"],row["x"]
        if row["observed"]:
            observed[y,x]=True
            if row["reading"]=="dark":
                dark[y,x]=True
        else:
            unsupported[y,x]=True
    return observed,dark,unsupported


def _attach_orientation_ledger(frame,options,report,arrays):
    """Record the adopted dot plan and read the eight fixed sites on the original patch.

    The unmarked coupon finish is light everywhere, so the ledger also confirms each
    chosen dot site is available before a dot hides that original coating.
    """
    bounds=report["guidance"]["bounds_xyxy"]
    cutoff_dark=dark_limit(options)
    light,valid=luminance_from_frame(frame)
    site_rows=_site_readings(frame,light,bounds,cutoff_dark)
    unavailable=[row["site"] for row in site_rows if not row["observed"]]
    if unavailable:
        raise InputError("Photograph all eight fixed reading sites before saving the dot plan.")
    preexisting=[row["site"] for row in site_rows if row["reading"]=="dark"]
    if preexisting:
        raise InputError("The original finish must read light at every site before dots are applied.")
    pixels=[(row["x"],row["y"]) for row in site_rows]
    decision=marks.decode_orientation(site_rows)
    guidance=report["guidance"]
    guidance["orientation_marks"]={
        "schema":marks.MARK_SCHEMA,
        "dark_floor":cutoff_dark,
        "reference_dot_sites":list(marks.REFERENCE_DOT_SITES),
        "site_pixels":pixels,
        "orientation_patterns":decision["orientation_patterns"],
    }
    report["orientation_marks"]={
        **{key:decision[key] for key in ("schema","reference_dot_sites","site_layout",
                                         "orientation_patterns","site_readings","decision")},
        "adopted_plan":{
            "dot_count":len(marks.REFERENCE_DOT_SITES),
            "dots":[
                {"site":site,"position":marks.SITE_NAMES[site],
                 "kind":"corner" if site in marks.CORNER_SITES else "edge midpoint","x":pixels[site][0],"y":pixels[site][1]}
                for site in marks.REFERENCE_DOT_SITES
            ],
            "corner_inspection_sites_kept_light":[
                marks.SITE_NAMES[site] for site in marks.CORNER_SITES
                if site not in marks.REFERENCE_DOT_SITES
            ],
            "edge_midpoint_sites_kept_light":[
                marks.SITE_NAMES[site] for site in marks.EDGE_SITES
                if site not in marks.REFERENCE_DOT_SITES
            ],
            "intact_recognises_four_orientations":True,
            "single_dot_loss_still_unique":True,
        },
        "legend":"Two dots (one corner, one non-adjacent side midpoint) name a unique orientation even after one dot wears away.",
    }
    report["decision"]={"usable":True,"reason":"The adopted two-dot plan is saved against an unmarked light finish."}
    observed,dark,unsupported=_mark_planes(frame,site_rows)
    planned=np.zeros(frame.shape,dtype=bool)
    for site in marks.REFERENCE_DOT_SITES:
        row=site_rows[site]
        planned[row["y"],row["x"]]=True
    arrays["support"]=arrays["support"]|observed
    arrays["selection"]=arrays.get("selection",np.zeros(frame.shape,dtype=bool))|observed
    arrays["planned_dots"]=planned
    arrays["uncertain"]=arrays.get("uncertain",np.zeros(frame.shape,dtype=bool))|unsupported
    report["statistics"].update({
        "orientation_sites":8,"orientation_sites_observed":sum(row["observed"] for row in site_rows),
        "orientation_dots_planned":len(marks.REFERENCE_DOT_SITES),
        "corner_sites_reserved_original":sum(
            site not in marks.REFERENCE_DOT_SITES for site in marks.CORNER_SITES),
    })


def _attach_orientation_repeat(frame,guide,report,arrays,bounds):
    """Read the eight sites on an independent photo and decode the still-possible turns."""
    plan=guide["orientation_marks"]
    cutoff_dark=dark_limit(plan)
    light,_=luminance_from_frame(frame)
    saved_pixels=[tuple(pair) for pair in plan["site_pixels"]]
    actual=_site_pixel_rows(frame,bounds)
    if [tuple(pair) for pair in actual]!=saved_pixels:
        raise InputError("The repeat reading sites no longer match the saved coupon frame.")
    site_rows=[
        marks.read_site(frame,light,index,col,row,cutoff_dark)
        for index,(col,row) in enumerate(actual)
    ]
    decision=marks.decode_orientation(site_rows)
    report["orientation_marks"]=decision
    # Surface the decision at report top level so the shared review gate applies unchanged.
    report["decision"]=decision["decision"]
    observed,dark,unsupported=_mark_planes(frame,site_rows)
    arrays["support"]=arrays["support"]|observed
    arrays["selection"]=arrays.get("selection",np.zeros(frame.shape,dtype=bool))|dark
    arrays["uncertain"]=arrays.get("uncertain",np.zeros(frame.shape,dtype=bool))|unsupported
    report["statistics"].update({
        "orientation_sites":8,
        "orientation_sites_observed":sum(row["observed"] for row in site_rows),
        "orientation_sites_unobserved":sum(row["reading"]=="unobserved" for row in site_rows),
        "dark_dots_observed":sum(row["reading"]=="dark" for row in site_rows),
        "possible_orientation_count":len(decision["possible_orientations"]),
        "orientation_confirmed":int(decision["decision"]["usable"]),
        "orientation_mismatch":int(decision["mismatch"]),
    })


def finish_bands(frame,options):
    bounds=box_for(frame,options)
    scope,outline=box_members(frame.shape,bounds)
    lux,valid=luminance_from_frame(frame)
    cutoff=limit(options)
    left,top,right,bottom=bounds
    stride=integer(options.get("band_px",10),"Original coupon finish strip height",1,100)
    table=[]
    for y in range(top,bottom+1,stride):
        stop=min(bottom+1,y+stride)
        sample=np.s_[y:stop,left:right+1]
        table.append({"first_original_row":y,"last_original_row":stop-1,
                      **patch_summary(lux[sample],valid[sample],scope[sample],cutoff)})
    actual=scope&valid
    return {
        "title":"Native coupon finish bands","annotation":outline,"bands":table,
        "statistics":{"native_bands":len(table),"observed_pixels":int(actual.sum())},
        "legend":"Reports fixed original bands without substituting plate colors for missing sites.",
    },{"main":np.where(actual,lux,np.nan),"support":actual,"selection":actual&(lux>=cutoff)}


def finish_spots(frame,options):
    outline,scope=read_polygon(options.get("points"),frame.shape)
    lux,valid=luminance_from_frame(frame)
    actual=scope&valid
    cutoff=value_range(options.get("dark_floor",.23),"Original upper dark mark light",0.,1.)
    marked=actual&(lux<=cutoff)
    groups,n=label(marked)
    threshold=integer(options.get("minimum_pixels",6),"Minimum measured plate mark area",1,16000)
    items=summaries(groups,lux,frame.metadata.mm_per_pixel,threshold,120)
    return {"title":"Native coupon finish marks","annotation":outline.tolist(),"components":items,
        "statistics":{"observed_pixels":int(actual.sum()),"dark_finish_sites":int(marked.sum()),
                      "observed_groups":n,"listed_groups":len(items)},
        "legend":"Measures original dark markings separately from unavailable photo evidence."}, {
        "main":np.where(actual,lux,np.nan),"support":actual,
        "selection":np.isin(groups,[item["patch"] for item in items]),"uncertain":scope&~valid}


def finish_cells(frame,options):
    outline,scope=read_polygon(options.get("points"),frame.shape)
    actual=scope&frame.valid
    lab=rgb_lab(frame.rgb)
    step=integer(options.get("cell_px",14),"Width of each original coupon finish cell",3,120)
    plane=np.full(frame.shape,np.nan)
    values=[]
    for y in range(0,frame.shape[0],step):
        for x in range(0,frame.shape[1],step):
            patch=np.s_[y:y+step,x:x+step]
            keep=actual[patch]
            measured=lab[patch][keep]
            if not len(measured):
                continue
            color=np.median(measured,axis=0)
            plane[patch][keep]=color[0]
            values.append({"original_x":x,"original_y":y,"observed_sites":len(measured),
                           "median_lab":[rounded(value,7) for value in color]})
    return {
        "title":"Native coupon finish color cells","annotation":outline.tolist(),"cells":values,
        "statistics":{"finish_cells":len(values),"observed_pixels":int(actual.sum())},
        "legend":"Reads fixed cell colors from actual supported coupon finish pixels."}, {
        "main":plane,"support":actual,"selection":actual}


def finish_change(first,second,options):
    same_grid(first,second)
    outline,scope=read_polygon(options.get("points"),first.shape)
    a,va=luminance_from_frame(first)
    b,vb=luminance_from_frame(second)
    actual=scope&va&vb
    shift=np.where(actual,b-a,np.nan)
    cutoff=value_range(options.get("finish_change_limit",.09),"Minimum coupon finish light change",.001,1.)
    gain=actual&(shift>=cutoff)
    loss=actual&(shift<=-cutoff)
    return {
        "title":"Paired coupon finish change","annotation":outline.tolist(),
        "statistics":{"same_original_sites":int(actual.sum()),"original_coverage":share(actual.sum(),scope.sum()),
                      "brighter_sites":int(gain.sum()),"darker_sites":int(loss.sum()),
                      "mean_light_change":rounded(shift[actual].mean(),7) if actual.any() else None},
        "legend":"Provides the signed light change from two independently measured original plate images.",
    },{"main":shift,"support":actual,"selection":gain,"unusual":loss,"uncertain":scope&~actual}
