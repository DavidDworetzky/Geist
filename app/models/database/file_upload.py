import datetime
from dataclasses import dataclass

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Session, defer, relationship

from app.models.database.database import Base, SessionLocal
from app.models.database.encrypted_types import EncryptedLargeBinary, EncryptedText
from app.models.database.job import Job, JobStatus


def active_file_jobs(session: Session, user_id: int) -> dict[str, str]:
    rows = session.query(Job.dedupe_key, Job.status).filter(
        Job.user_id == user_id, Job.kind == "file.process",
        Job.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
    )
    return {key: status for key, status in rows if key}


def file_status(file, jobs: dict[str, str]) -> str:
    """Only completed, nonempty extractions can supply searchable content."""
    active = jobs.get(f"file.process:{file.file_id}")
    if active:
        return "processing" if active == JobStatus.RUNNING.value else "waiting"
    if file.processing_error:
        if file.processing_error.startswith("Needs text recognition."):
            return "needs_text_recognition"
        if file.processing_error.startswith(("Unsupported", "Text extraction not supported")):
            return "unsupported"
        return "failed"
    if not file.is_processed:
        return "waiting"
    return "searchable" if file.extracted_text and file.extracted_text.strip() else "failed"


class FileUpload(Base):
    __tablename__ = "file_uploads"

    file_id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String, nullable=False)
    original_filename = Column(String, nullable=False)
    file_data = Column(
        EncryptedLargeBinary(aad="file_uploads.file_data"), nullable=False
    )  # Store file as encrypted BLOB when storage key is active
    file_size = Column(Integer, nullable=False)  # Size in bytes
    mime_type = Column(String, nullable=False)
    file_hash = Column(String, nullable=False)  # SHA-256 hash for deduplication
    upload_date = Column(DateTime, default=datetime.datetime.utcnow)
    user_id = Column(Integer, ForeignKey("geist_user.user_id"), nullable=False)

    # Extracted content for searchability (encrypted at rest when storage key is active)
    extracted_text = Column(
        EncryptedText(aad="file_uploads.extracted_text")
    )  # For PDFs and text files
    is_processed = Column(Boolean, default=False)
    processing_error = Column(String)  # Store any processing errors

    # Relationships
    user = relationship("GeistUser", backref="uploaded_files")


@dataclass
class FileUploadModel:
    file_id: int | None = None
    filename: str = ""
    original_filename: str = ""
    file_data: bytes = b""
    file_size: int = 0
    mime_type: str = ""
    file_hash: str = ""
    upload_date: datetime.datetime | None = None
    user_id: int = 0
    extracted_text: str | None = None
    is_processed: bool = False
    processing_error: str | None = None
    processing_status: str = "waiting"

    @property
    def searchable_text(self) -> str | None:
        return self.extracted_text if self.processing_status == "searchable" else None

    @property
    def visible_error(self) -> str | None:
        return None if self.processing_status in ("waiting", "processing") else self.processing_error


@dataclass
class FileUploadResponse:
    file_id: int
    filename: str
    original_filename: str
    file_size: int
    mime_type: str
    upload_date: datetime.datetime
    user_id: int
    is_processed: bool
    processing_error: str | None = None
    processing_status: str = 'waiting'


def create_file_upload(file_upload: FileUploadModel) -> FileUploadModel:
    """Create a new file upload record"""
    with SessionLocal() as session:
        db_file = FileUpload(
            filename=file_upload.filename,
            original_filename=file_upload.original_filename,
            file_data=file_upload.file_data,
            file_size=file_upload.file_size,
            mime_type=file_upload.mime_type,
            file_hash=file_upload.file_hash,
            user_id=file_upload.user_id,
            extracted_text=file_upload.extracted_text,
            is_processed=file_upload.is_processed,
            processing_error=file_upload.processing_error,
        )
        session.add(db_file)
        session.commit()
        session.refresh(db_file)

        return FileUploadModel(
            file_id=db_file.file_id,
            filename=db_file.filename,
            original_filename=db_file.original_filename,
            file_data=db_file.file_data,
            file_size=db_file.file_size,
            mime_type=db_file.mime_type,
            file_hash=db_file.file_hash,
            upload_date=db_file.upload_date,
            user_id=db_file.user_id,
            extracted_text=db_file.extracted_text,
            is_processed=db_file.is_processed,
            processing_error=db_file.processing_error,
            processing_status=file_status(db_file, active_file_jobs(session, db_file.user_id)),
        )


def get_file_upload_by_id(file_id: int) -> FileUploadModel | None:
    """Get file upload by ID"""
    with SessionLocal() as session:
        db_file = session.query(FileUpload).filter_by(file_id=file_id).first()
        if not db_file:
            return None

        return FileUploadModel(
            file_id=db_file.file_id,
            filename=db_file.filename,
            original_filename=db_file.original_filename,
            file_data=db_file.file_data,
            file_size=db_file.file_size,
            mime_type=db_file.mime_type,
            file_hash=db_file.file_hash,
            upload_date=db_file.upload_date,
            user_id=db_file.user_id,
            extracted_text=db_file.extracted_text,
            is_processed=db_file.is_processed,
            processing_error=db_file.processing_error,
            processing_status=file_status(db_file, active_file_jobs(session, db_file.user_id)),
        )


def get_files_by_user(user_id: int, skip: int = 0, limit: int = 100) -> list[FileUploadResponse]:
    """Get files uploaded by a specific user"""
    with SessionLocal() as session:
        jobs = active_file_jobs(session, user_id)
        files = (
            session.query(FileUpload).options(defer(FileUpload.file_data))
            .filter_by(user_id=user_id).order_by(FileUpload.file_id.desc())
            .offset(skip).limit(limit).all()
        )

        return [
            FileUploadResponse(
                file_id=f.file_id,
                filename=f.filename,
                original_filename=f.original_filename,
                file_size=f.file_size,
                mime_type=f.mime_type,
                upload_date=f.upload_date,
                user_id=f.user_id,
                is_processed=f.is_processed,
                processing_error=f.processing_error,
                processing_status=file_status(f, jobs),
            )
            for f in files
        ]


def get_file_by_hash(file_hash: str, user_id: int) -> FileUploadModel | None:
    """Check if file with given hash already exists"""
    with SessionLocal() as session:
        db_file = session.query(FileUpload).filter_by(file_hash=file_hash, user_id=user_id).first()
        if not db_file:
            return None

        return FileUploadModel(
            file_id=db_file.file_id,
            filename=db_file.filename,
            original_filename=db_file.original_filename,
            file_data=db_file.file_data,
            file_size=db_file.file_size,
            mime_type=db_file.mime_type,
            file_hash=db_file.file_hash,
            upload_date=db_file.upload_date,
            user_id=db_file.user_id,
            extracted_text=db_file.extracted_text,
            is_processed=db_file.is_processed,
            processing_error=db_file.processing_error,
            processing_status=file_status(db_file, active_file_jobs(session, db_file.user_id)),
        )


def delete_file_upload(file_id: int, user_id: int) -> bool:
    """Delete file upload (only if owned by user)"""
    with SessionLocal() as session:
        db_file = session.query(FileUpload).filter_by(file_id=file_id, user_id=user_id).first()
        if not db_file:
            return False

        session.delete(db_file)
        session.commit()
        return True


def update_file_processing_status(
    file_id: int, extracted_text: str | None = None, processing_error: str | None = None
):
    """Update file processing status and extracted text"""
    with SessionLocal() as session:
        db_file = session.query(FileUpload).filter_by(file_id=file_id).first()
        if db_file:
            db_file.extracted_text = extracted_text
            db_file.is_processed = extracted_text is not None or processing_error is not None
            db_file.processing_error = processing_error
            session.commit()
