"""Image ingestion → Supabase Storage + `uploads` row."""

from __future__ import annotations

import logging

import re
from pathlib import Path
from typing import Annotated


from uuid import uuid4




from fastapi import APIRouter, Depends, File, HTTPException, UploadFile




from fastapi_service.app.settings import HEATMAP_BUCKET, STORAGE_UPLOADS, UPLOAD_BUCKET, backend_root




from fastapi_service.app.supabase_data import insert_upload




from fastapi_service.app.supabase_security import require_user




from fastapi_service.app.supabase_storage import upload_bytes






logger = logging.getLogger(__name__)




router = APIRouter(tags=["uploads"])




def _object_key(user_sub: str, token: str, filename: str | None) -> str:


    stem = Path(filename or "capture.png").name


    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", stem)[:96] or "image.png"


    ext = Path(stem).suffix or ".png"


    stem_base = Path(stem).stem[:64] or "upload"


    return f"{user_sub}/{token}_{stem_base}{ext}"




@router.post("/upload-image")


async def upload_image(


    user: Annotated[dict, Depends(require_user)],


    file: Annotated[UploadFile, File(...)],


) -> dict:




    suffix = uuid4().hex




    user_sub = str(user.get("sub"))


    key = _object_key(user_sub, suffix, file.filename)




    try:




        contents = await file.read()




    except Exception as exc:




        logger.exception("upload.read.failed")




        raise HTTPException(status_code=400, detail={"code": "read_failed", "message": repr(exc)}) from exc




    ct = file.content_type or "application/octet-stream"






    try:




        upload_bytes(bucket=UPLOAD_BUCKET, storage_path=key, data=contents, content_type=ct)




        inserted = insert_upload(


            {


                "user_id": user_sub,


                "storage_bucket": UPLOAD_BUCKET,



                "storage_path": key,




                "content_type": ct,






            }


        )


        snapshot = inserted[0] if isinstance(inserted, list) and inserted else inserted




    except RuntimeError:




        logger.exception("upload.supabase_credentials_missing")


        fname = STORAGE_UPLOADS / Path(key).name


        fname.parent.mkdir(parents=True, exist_ok=True)


        fname.write_bytes(contents)


        raise HTTPException(


            status_code=500,



            detail={


                "code": "supabase_credentials_missing",




                "message": "Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY.",


                "fallback": {"path": str(fname.relative_to(backend_root()))},




            },



        )




    except Exception as exc:




        logger.exception("upload.persist_failed")


        fname = STORAGE_UPLOADS / Path(key).name


        fname.parent.mkdir(parents=True, exist_ok=True)


        fname.write_bytes(contents)


        raise HTTPException(


            status_code=500,





            detail={


                "code": "upload_persist_failed",



                "message": repr(exc),




                "fallback": {"path": str(fname.relative_to(backend_root()))},




            },



        )




    logger.info("upload.ok user=%s path=%s", user_sub, key)


    return {


        "status": "stored",




        "bucket": UPLOAD_BUCKET,





        "heatmap_bucket_hint": HEATMAP_BUCKET,




        "storage_path": key,





        "record": snapshot,





    }







__all__ = ["router"]
