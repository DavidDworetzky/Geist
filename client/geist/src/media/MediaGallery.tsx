import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import '../Media.css';
import { MediaCard } from './MediaCard';
import { hasPendingMediaJobs, MediaJob } from './types';
import { useMediaQuery } from './useMediaQuery';

export default function MediaGallery() {
  const [kind, setKind] = useState('');
  const [offset, setOffset] = useState(0);
  const { data, error, reload } = useMediaQuery<MediaJob[]>(
    '/jobs?offset=' + offset + (kind ? '&kind=' + kind : ''),
    hasPendingMediaJobs,
  );

  return (
    <section className="models-page">
      <div className="page-header">
        <div>
          <p className="section-eyebrow">On this device</p>
          <h2>Media</h2>
          <p>Files and prompts stay here after chat deletion. Delete them here to remove them.</p>
        </div>
        <select
          aria-label="Media type"
          value={kind}
          onChange={(e) => {
            setKind(e.target.value);
            setOffset(0);
          }}
        >
          <option value="">All media</option>
          <option value="image">Images</option>
          <option value="video">Videos</option>
        </select>
      </div>
      {error && <p role="alert">{error}</p>}
      {data?.length === 0 && (
        <p>
          No generations here yet. <Link to="/chat">Create in chat</Link>
        </p>
      )}
      <div className="media-grid">
        {data?.map((job) => (
          <MediaCard key={job.id} id={job.id} job={job} gallery refresh={reload} />
        ))}
      </div>
      <div className="media-actions">
        {offset > 0 && <button onClick={() => setOffset(offset - 24)}>Newer</button>}
        {data?.length === 24 && <button onClick={() => setOffset(offset + 24)}>Older</button>}
      </div>
    </section>
  );
}
