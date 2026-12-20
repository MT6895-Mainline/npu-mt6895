// SPDX-License-Identifier: MIT
#include <string.h>
#include "npud_internal.h"

/* The connection worker owns its handles. Only the identity is read by
 * other threads. An asynchronous job holds a model reference of its own. */
static pthread_mutex_t sessions_mu = PTHREAD_MUTEX_INITIALIZER;
static struct inference_session sessions[MAX_SESSIONS];
static uint64_t next_session = 1;

static struct inference_session *find_owned(int cidx, uint64_t sid)
{
	struct inference_session *found = NULL;
	pthread_mutex_lock(&sessions_mu);
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		const struct session *owner = &sessions[i].owner;
		if (owner->id && owner->client_idx == cidx && (!sid || owner->id == sid)) {
			found = &sessions[i];
			break;
		}
	}
	pthread_mutex_unlock(&sessions_mu);
	return found;
}

struct inference_session *find_session(int cidx, uint64_t sid)
{
	return sid ? find_owned(cidx, sid) : NULL;
}

struct inference_session *alloc_session_slot(int cidx)
{
	struct inference_session *s = NULL;
	pthread_mutex_lock(&sessions_mu);
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		if (sessions[i].owner.id)
			continue;
		s = &sessions[i];
		*s = (struct inference_session){ .owner = { cidx, next_session++ } };
		break;
	}
	pthread_mutex_unlock(&sessions_mu);
	return s;
}

void release_session(struct inference_session *s)
{
	if (s->model) {
		npu_sched_detach_session(g_sched, s->owner.client_idx, s->owner.id);
		put_model(s->model);
	}
	pthread_mutex_lock(&sessions_mu);
	s->owner.id = 0;
	pthread_mutex_unlock(&sessions_mu);
}

void close_client_sessions(int cidx)
{
	npu_sched_detach_client(g_sched, cidx);
	struct inference_session *s;
	while ((s = find_owned(cidx, 0)) != NULL)
		release_session(s);
}

struct model_slot {
	const struct model_ops *ops;
	struct model_key key;
	struct model_instance *model;
	unsigned refs; /* sessions plus queued or running jobs */
	bool retiring;
};

static struct model_slot models[MAX_MODEL_INSTANCES];
static pthread_mutex_t models_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t models_changed = PTHREAD_COND_INITIALIZER;

static bool matches(const struct model_slot *slot, const struct model_ops *ops,
		    const struct model_key *key)
{
	return !slot->retiring && slot->ops == ops && slot->key.bytes == key->bytes &&
	       !memcmp(&slot->key.opts, &key->opts, sizeof(key->opts));
}

enum file_match probe_file_model(struct inference_session *s, const struct model_ops *ops,
				 const struct model_key *key)
{
	if (key->opts.flags & NPU_OPT_NO_CACHE)
		return FILE_MISS;
	enum file_match match = FILE_MISS;
	pthread_mutex_lock(&models_mu);
	for (size_t i = 0; i < MAX_MODEL_INSTANCES; i++) {
		struct model_slot *slot = &models[i];
		if (!matches(slot, ops, key))
			continue;
		match = FILE_CANDIDATE;
		if (!key->inode || !slot->model || slot->key.device != key->device ||
		    slot->key.inode != key->inode)
			continue;
		slot->refs++;
		s->model = slot->model;
		match = FILE_SHARED;
		break;
	}
	pthread_mutex_unlock(&models_mu);
	return match;
}

/* A reserved slot holds an immutable key while the backend loads outside
 * the lock. Only other opens of this specific key need to wait. */
int reserve_model(struct inference_session *s, const struct model_ops *ops,
		  const struct model_key *key, struct model_slot **pending)
{
	*pending = NULL;
	pthread_mutex_lock(&models_mu);
	for (;;) {
		struct model_slot *empty = NULL;
		bool wait = false;
		for (size_t i = 0; i < MAX_MODEL_INSTANCES; i++) {
			struct model_slot *slot = &models[i];
			if (!slot->ops) {
				if (!empty)
					empty = slot;
				continue;
			}
			if ((key->opts.flags & NPU_OPT_NO_CACHE) || !matches(slot, ops, key) ||
			    key->hash != slot->key.hash || !!key->content != !!slot->key.content ||
			    (key->content && memcmp(slot->key.content, key->content, key->bytes)))
				continue;
			if (!slot->model) {
				wait = true;
				break;
			}
			slot->refs++;
			s->model = slot->model;
			pthread_mutex_unlock(&models_mu);
			return NPU_OK;
		}
		if (wait) {
			pthread_cond_wait(&models_changed, &models_mu);
			continue;
		}
		if (!empty) {
			pthread_mutex_unlock(&models_mu);
			return NPU_ERR_LIMIT;
		}
		*empty = (struct model_slot){ .ops = ops, .key = *key };
		*pending = empty;
		pthread_mutex_unlock(&models_mu);
		return NPU_OK;
	}
}

void publish_model(struct inference_session *s, struct model_slot *slot, struct model_instance *m)
{
	pthread_mutex_lock(&models_mu);
	if (m) {
		m->slot = (size_t)(slot - models);
		m->ops = slot->ops;
		slot->refs = 1;
		slot->model = m;
		s->model = m;
	} else {
		*slot = (struct model_slot){0};
	}
	pthread_cond_broadcast(&models_changed);
	pthread_mutex_unlock(&models_mu);
}

void retain_model(struct model_instance *m)
{
	pthread_mutex_lock(&models_mu);
	models[m->slot].refs++;
	pthread_mutex_unlock(&models_mu);
}

void put_model(struct model_instance *m)
{
	struct model_slot *slot = &models[m->slot];
	pthread_mutex_lock(&models_mu);
	if (--slot->refs) {
		pthread_mutex_unlock(&models_mu);
		return;
	}
	/* Keep the resource index reserved until vendor destruction ends. */
	slot->retiring = true;
	pthread_mutex_unlock(&models_mu);
	m->ops->destroy(m);
	pthread_mutex_lock(&models_mu);
	*slot = (struct model_slot){0};
	pthread_mutex_unlock(&models_mu);
}
